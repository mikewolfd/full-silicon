/-
  SO3DesignQuantProofs.lean
  ===================
  Pure-Init Lean 4.36 Algebraic Formalization for Theorem #4:
  Spherical-t-Design Tensor Isotropy, Concrete Lattice Automorphisms (D_4, E_8, BW_16),
  Exact USQ (Z^d) L^2/L^4/L^6 Bounds, Rational Moment Certificates, and SO(3) Degree-l<=3
  Spherical-Harmonic Block-Norm Separation.

  ZERO external dependencies (pure Lean 4.36 `Init` + built-in `Lean.Grind`),
  ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO custom axioms.
  Axioms strictly within `[propext, Classical.choice, Quot.sound]`.

  Formalization Scope Card (Exact Boundary Between Machine-Checked Lean and External Steps):
  1. PROVED IN LEAN 4 (this file):
     - Degree-2/4/6 symmetric tensor moment normal forms (`moment{2,4,6}_of_even_trans`).
     - Concrete orthogonal integer lattice automorphisms & involutions:
         * `D_4` (`In2D4`): `H4_orth`, `H4Int_preserves_D4`, `H4Int_involutive`, sign-flips & swaps.
         * `E_8` (`In2E8`): `QE8_orth`, `QE8Int_preserves_E8`, `QE8Int_involutive`, weight-2 sign flips & swaps.
         * `BW_16` (`InSqrt2BW16`): `H16_orth`, `H16Int_preserves_BW16`, `H16Int_involutive`, `RM(2,4)` sign flips
           (`rm2_sign_flips_preserve_BW16`, deriving BOTH `EvenMult4` and `EvenMult6` from weight-4 2-flats in `RM(2,4)`),
           AND `GA(4,2)` affine coordinate permutations (`ga42_preserves_BW16`, `ga42_is_3_transitive`, deriving
           `Trans2On4` and `Trans3On6` constructively with ZERO remaining unproved `BW_16` group-action hypotheses!).
     - Algebraic spherical t-design sufficiency:
         * `D_4`: deg-4 isotropy + explicit `H4`-invariant deg-6 anisotropy witness `I6_F4`.
         * `E_8`: deg-4 and deg-6 isotropy (deriving `EvenMult6` from weight-2 sign flips) PLUS direct
           first-shell 240-root spherical 7-design isotropy (`e8_first_shell_240_spherical_7_design`: exact
           `60*‖u‖^2`, `36*‖u‖^4`, `30*‖u‖^6` over all 240 `E_8` roots!).
         * `BW_16`: deg-4 and deg-6 isotropy directly from `Aut(BW_16)` generators (`bw16_spherical_7_design_isotropy_deg4_from_aut`,
           `bw16_spherical_7_design_isotropy_deg6_from_aut` — zero assumed `EvenMult4/6` or `Trans2/3`!).
     - Exact `USQ` (`Z^d`) polynomial moment bounds for ALL `d >= 1` on `S^{d-1}`:
         * `usq_m2_isotropic_trap`, `usq_m4_exact_bounds`, AND `usq_m6_exact_bounds` (exact SOS proof!).
     - Exact rational identities/inequalities (`e8_vs_usq_exact_moment_certificates`) on rational
       Voronoi constants (`929/12960`, `110567/8553600`, `15018865/4483454976`, `251/26880`, `173/20160`).
     - Real SH `l = 0..3` addition theorem, `SO(3)` view-angle `L^2/L^4/L^6` invariance of `BW_16`
       and aligned `(0+3)|(1+2)` `E_8 x E_8`, `USQ` `L^4` anisotropy witness, UNCONDITIONAL
       `naive_e8_blocking_breaks_so3_l4_isotropy_unconditional`, `O(3)_color x SO(3)_view` commutativity &
       `3x3` AC color-covariance invariance (`o3_color_so3_view_commutativity_and_cov_invariance`,
       `ycocg_not_orthogonal`), and the Finite-Rate Even-`M` Central-Symmetry Impossibility Theorem
       (`even_cardinality_centrally_symmetric_with_zero_impossible`).
     - Concrete `Rat` non-vacuity instantiation (`rat_nonvacuity_witness`).
  2. VERIFIED EXTERNALLY (Exact Rational Python/SymPy — NOT proved in Lean):
     - Exact Voronoi simplex integrations producing the rational literals (`929/12960`, etc.) in
       `phase1_falsify.py` and `blind_review/audit_exact_math.py`.
     - Measure-theoretic bridge: defining `V(Lambda)` and Lebesgue expectation `T_{2m} = E_{V(Lambda)}[e^{⊗2m}]`,
       inheritance of `Aut(Lambda)` invariance by `T_{2m}`, and high-rate subtractive-dither block independence.
     - Monte Carlo / representation-theoretic values for `BW_16`, `BW_32`, `L_5`, and `Lambda_24` (Paper #5).
-/

open Lean.Grind

namespace SO3DesignQuant

/-! ### Part 1: Finite Sums over `Fin d` and Ordered-Field Lemmas -/

/-- Exact finite sum `∑_{i : Fin d} f i` in any additive monoid (pure `Init`). -/
def finSum {α : Type} [Add α] [OfNat α 0] : {d : Nat} → (Fin d → α) → α
  | 0, _ => 0
  | d + 1, f => finSum (fun i : Fin d => f i.castSucc) + f ⟨d, Nat.lt_succ_self d⟩

section FieldAlgebra
variable {K : Type} [Field K]

theorem finSum_zero {d : Nat} : finSum (fun _ : Fin d => (0 : K)) = 0 := by
  induction d with
  | zero => rfl
  | succ d ih => simp [finSum, ih]; grind

theorem finSum_add {d : Nat} (f g : Fin d → K) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction d with
  | zero => simp [finSum]; grind
  | succ d ih => simp [finSum, ih]; grind

theorem finSum_sub {d : Nat} (f g : Fin d → K) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  induction d with
  | zero => simp [finSum]; grind
  | succ d ih => simp [finSum, ih]; grind

theorem finSum_const_mul {d : Nat} (c : K) (f : Fin d → K) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction d with
  | zero => simp [finSum]; grind
  | succ d ih => simp [finSum, ih]; grind

theorem finSum_mul_const {d : Nat} (f : Fin d → K) (c : K) :
    finSum (fun i => f i * c) = finSum f * c := by
  induction d with
  | zero => simp [finSum]; grind
  | succ d ih => simp [finSum, ih]; grind

theorem finSum_congr {d : Nat} {f g : Fin d → K} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction d with
  | zero => rfl
  | succ d ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h ⟨d, Nat.lt_succ_self d⟩]

/-- Natural-number cast into any `Lean.Grind.Field K`. -/
def natK {K : Type} [Field K] (n : Nat) : K :=
  @NatCast.natCast K Semiring.natCast n

theorem natK_zero {K : Type} [Field K] : natK (K := K) 0 = 0 := by
  unfold natK; exact (Semiring.ofNat_eq_natCast 0).symm

theorem natK_succ {K : Type} [Field K] (n : Nat) : natK (K := K) (n + 1) = natK n + 1 := by
  unfold natK; exact Semiring.natCast_succ n

theorem finSum_const {d : Nat} (c : K) :
    finSum (fun _ : Fin d => c) = natK d * c := by
  induction d with
  | zero =>
    simp only [finSum, natK_zero]; grind
  | succ d ih =>
    simp only [finSum, ih, natK_succ]; grind

theorem finSum_4 (f : Fin 4 → K) : finSum f = f 0 + f 1 + f 2 + f 3 := by
  simp only [finSum]; grind

theorem finSum_8 (f : Fin 8 → K) :
    finSum f = f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 := by
  simp only [finSum]; grind

theorem finSum_16 (f : Fin 16 → K) :
    finSum f =
      f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 +
      f 8 + f 9 + f 10 + f 11 + f 12 + f 13 + f 14 + f 15 := by
  simp only [finSum]; grind

theorem finSum_ite_eq {d : Nat} (a : Fin d) (f : Fin d → K) :
    finSum (fun i : Fin d => if i = a then f i else 0) = f a := by
  induction d with
  | zero => exact Fin.elim0 a
  | succ d ih =>
    simp only [finSum]
    by_cases ha : a.val = d
    · have ha_eq : a = ⟨d, Nat.lt_succ_self d⟩ := Fin.ext ha
      subst ha_eq
      have h0 : finSum (fun i : Fin d => if i.castSucc = ⟨d, Nat.lt_succ_self d⟩ then f i.castSucc else 0) = 0 := by
        rw [finSum_congr (g := fun _ => 0)]
        · exact finSum_zero
        · intro i
          have hne : i.castSucc ≠ ⟨d, Nat.lt_succ_self d⟩ := by
            intro heq
            have hval : i.val = d := congrArg Fin.val heq
            have hlt : i.val < d := i.isLt
            omega
          simp [hne]
      rw [h0]
      simp only [↓reduceIte]
      grind
    · have hlt : a.val < d := by have := a.isLt; omega
      let a' : Fin d := ⟨a.val, hlt⟩
      have ha_eq : a = a'.castSucc := Fin.ext rfl
      have hne_last : (⟨d, Nat.lt_succ_self d⟩ : Fin (d + 1)) ≠ a := by
        intro heq
        have hval : d = a.val := congrArg Fin.val heq
        omega
      simp only [hne_last, ↓reduceIte]
      have hcast : finSum (fun i : Fin d => if i.castSucc = a then f i.castSucc else 0) =
                   finSum (fun i : Fin d => if i = a' then f i.castSucc else 0) := by
        apply finSum_congr
        intro i
        have hiff : i.castSucc = a ↔ i = a' := by
          constructor <;> intro heq <;> exact Fin.ext (by have := congrArg Fin.val heq; simpa [a'] using this)
        simp [hiff]
      rw [hcast, ih a' (fun i => f i.castSucc)]
      have : f a'.castSucc = f a := by rw [← ha_eq]
      grind

theorem finSum_swap {d1 d2 : Nat} (M : Fin d1 → Fin d2 → K) :
    finSum (fun i => finSum (fun j => M i j)) = finSum (fun j => finSum (fun i => M i j)) := by
  induction d1 with
  | zero =>
    simp only [finSum]
    rw [finSum_zero]
  | succ d1 ih =>
    simp only [finSum]
    rw [finSum_add, ih (fun i j => M i.castSucc j)]

/-- Norm-squared, 4th-power sum, and 6th-power sum of a vector `u : Fin d → K`. -/
def normSq {d : Nat} (u : Fin d → K) : K := finSum (fun i => (u i) ^ 2)
def sumPow4 {d : Nat} (u : Fin d → K) : K := finSum (fun i => (u i) ^ 4)
def sumPow6 {d : Nat} (u : Fin d → K) : K := finSum (fun i => (u i) ^ 6)

/-- Ordered-pair double sum `∑_{i,j} f i j`. -/
def finSum2 {d : Nat} (f : Fin d → Fin d → K) : K :=
  finSum (fun i => finSum (fun j => f i j))

theorem finSum_sq_eq_finSum2 {d : Nat} (a : Fin d → K) :
    (finSum a) ^ 2 = finSum2 (fun i j => a i * a j) := by
  have h1 : finSum2 (fun i j => a i * a j) = finSum (fun i => a i * finSum a) := by
    unfold finSum2
    apply finSum_congr
    intro i
    exact finSum_const_mul (a i) a
  rw [h1, finSum_mul_const]
  grind

theorem ofNat_ne_zero [IsCharP K 0] (n : Nat) (hn : n ≠ 0) : (OfNat.ofNat n : K) ≠ 0 := by
  rw [Semiring.ofNat_eq_natCast]
  intro h0
  have hmod := (IsCharP.natCast_eq_zero_iff (α := K) 0 n).mp h0
  simp at hmod
  exact hn hmod

theorem eq_zero_of_mul_nat_eq_zero [IsCharP K 0] (n : Nat) (hn : n ≠ 0) {a : K}
    (h : (OfNat.ofNat n : K) * a = 0) : a = 0 := by
  have hne : (OfNat.ofNat n : K) ≠ 0 := ofNat_ne_zero n hn
  have hinv : (OfNat.ofNat n : K)⁻¹ * (OfNat.ofNat n : K) = 1 := Field.inv_mul_cancel hne
  have hmul : (OfNat.ofNat n : K)⁻¹ * ((OfNat.ofNat n : K) * a) = 0 := by rw [h]; grind
  grind

end FieldAlgebra

section OrderedFieldLemmas
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

theorem add_nonneg_of {a b : K} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a + b := by
  have h1 : 0 + b ≤ a + b := (OrderedAdd.add_le_left_iff b).mp ha
  have h2 : 0 ≤ 0 + b := by grind
  exact Std.IsPreorder.le_trans 0 (0 + b) (a + b) h2 h1

theorem mul_nonneg_of {a b : K} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := by
  by_cases ha0 : a = 0
  · subst ha0; have : (0 : K) * b = 0 := by grind
    rw [this]; exact Std.IsPreorder.le_refl 0
  · by_cases hb0 : b = 0
    · subst hb0; have : a * (0 : K) = 0 := by grind
      rw [this]; exact Std.IsPreorder.le_refl 0
    · have ha_pos : 0 < a := by
        rw [Std.LawfulOrderLT.lt_iff]
        refine ⟨ha, ?_⟩
        intro hle; exact ha0 (Std.IsPartialOrder.le_antisymm a 0 hle ha)
      have hb_pos : 0 < b := by
        rw [Std.LawfulOrderLT.lt_iff]
        refine ⟨hb, ?_⟩
        intro hle; exact hb0 (Std.IsPartialOrder.le_antisymm b 0 hle hb)
      have hpos : 0 * b < a * b := OrderedRing.mul_lt_mul_of_pos_right ha_pos hb_pos
      have hpos' : 0 < a * b := by grind
      exact ((Std.LawfulOrderLT.lt_iff 0 (a * b)).mp hpos').1

theorem sq_nonneg_of (a : K) : 0 ≤ a ^ 2 := by
  rcases Std.IsLinearOrder.le_total 0 a with hpos | hneg
  · have := mul_nonneg_of hpos hpos; grind
  · have hneg' : 0 ≤ -a := by
      have := (OrderedAdd.add_le_left_iff (-a)).mp hneg; grind
    have := mul_nonneg_of hneg' hneg'; grind

theorem finSum_nonneg {d : Nat} {f : Fin d → K} (hf : ∀ i, 0 ≤ f i) : 0 ≤ finSum f := by
  induction d with
  | zero => exact Std.IsPreorder.le_refl 0
  | succ d ih =>
    simp only [finSum]
    exact add_nonneg_of (ih (fun i => hf i.castSucc)) (hf ⟨d, Nat.lt_succ_self d⟩)

theorem pos_inv_of_pos {a : K} (ha : 0 < a) : 0 < a⁻¹ := by
  have ha_le : 0 ≤ a := ((Std.LawfulOrderLT.lt_iff 0 a).mp ha).1
  have ha_ne : a ≠ 0 := by
    intro h0; rw [h0] at ha
    exact ((Std.LawfulOrderLT.lt_iff (0 : K) 0).mp ha).2 (Std.IsPreorder.le_refl 0)
  have hmul1 : a * a⁻¹ = 1 := by
    have := Field.inv_mul_cancel ha_ne; grind
  rcases Std.IsLinearOrder.le_total 0 a⁻¹ with h0 | h0
  · rw [Std.LawfulOrderLT.lt_iff]
    refine ⟨h0, ?_⟩
    intro hle0
    have heq0 : a⁻¹ = 0 := Std.IsPartialOrder.le_antisymm _ _ hle0 h0
    rw [heq0] at hmul1
    have h10 : (0 : K) = 1 := by grind
    have hlt := OrderedRing.zero_lt_one (R := K)
    rw [h10] at hlt
    exact ((Std.LawfulOrderLT.lt_iff (1 : K) 1).mp hlt).2 (Std.IsPreorder.le_refl 1)
  · have hneg : 0 ≤ -a⁻¹ := by
      have := (OrderedAdd.add_le_left_iff (-a⁻¹)).mp h0; grind
    have hprod := mul_nonneg_of ha_le hneg
    have hneg1 : (0 : K) ≤ -1 := by
      have : a * (-a⁻¹) = -1 := by grind
      rw [← this]; exact hprod
    have h1le0 : (1 : K) ≤ 0 := by
      have := (OrderedAdd.add_le_left_iff (1 : K)).mp hneg1; grind
    exact False.elim (((Std.LawfulOrderLT.lt_iff (0 : K) 1).mp OrderedRing.zero_lt_one).2 h1le0)

/-- Cauchy-Schwarz on `Fin d`: `(∑_i a_i)^2 ≤ d * ∑_i a_i^2`. -/
theorem finSum_sq_le_card_mul_sum_sq {d : Nat} (a : Fin d → K) :
    (finSum a) ^ 2 ≤ natK d * finSum (fun i => (a i) ^ 2) := by
  have hnonneg : 0 ≤ finSum2 (fun i j : Fin d => (a i - a j) ^ 2) := by
    unfold finSum2
    apply finSum_nonneg; intro i
    apply finSum_nonneg; intro j
    exact sq_nonneg_of (a i - a j)
  have hexpand : finSum2 (fun i j : Fin d => (a i - a j) ^ 2) =
      2 * (natK d * finSum (fun i => (a i) ^ 2) - (finSum a) ^ 2) := by
    have hsplit : finSum2 (fun i j : Fin d => (a i - a j) ^ 2) =
        finSum2 (fun i _ => (a i) ^ 2) - 2 * finSum2 (fun i j => a i * a j) +
        finSum2 (fun _ j => (a j) ^ 2) := by
      unfold finSum2
      have hstep : ∀ i : Fin d, finSum (fun j : Fin d => (a i - a j) ^ 2) =
          finSum (fun _ : Fin d => (a i) ^ 2) - 2 * finSum (fun j : Fin d => a i * a j) +
          finSum (fun j : Fin d => (a j) ^ 2) := by
        intro i
        have eq1 : (fun j : Fin d => (a i - a j) ^ 2) =
            (fun j : Fin d => ((a i) ^ 2 - 2 * (a i * a j)) + (a j) ^ 2) := by
          funext j; grind
        rw [eq1, finSum_add, finSum_sub, finSum_const_mul]
      rw [finSum_congr hstep, finSum_add, finSum_sub, finSum_const_mul]
    have hA : finSum2 (fun i _ : Fin d => (a i) ^ 2) = natK d * finSum (fun i => (a i) ^ 2) := by
      unfold finSum2
      rw [finSum_congr (fun i => finSum_const ((a i) ^ 2)), finSum_const_mul]
    have hB : finSum2 (fun _ j : Fin d => (a j) ^ 2) = natK d * finSum (fun j => (a j) ^ 2) := by
      unfold finSum2
      rw [finSum_const]
    rw [hsplit, hA, hB, ← finSum_sq_eq_finSum2]
    grind
  rw [hexpand] at hnonneg
  have h2pos : (0 : K) < 2 := by
    have h1 : (0 : K) < 1 := OrderedRing.zero_lt_one; grind
  have hhalf := mul_nonneg_of (((Std.LawfulOrderLT.lt_iff 0 (2 : K)⁻¹).mp (pos_inv_of_pos h2pos)).1) hnonneg
  have h2ne : (2 : K) ≠ 0 := by
    intro h0; rw [h0] at h2pos
    exact ((Std.LawfulOrderLT.lt_iff (0 : K) 0).mp h2pos).2 (Std.IsPreorder.le_refl 0)
  have hinv2 : (2 : K)⁻¹ * 2 = 1 := Field.inv_mul_cancel h2ne
  have hsub : 0 ≤ natK d * finSum (fun i => (a i) ^ 2) - (finSum a) ^ 2 := by
    have : (2 : K)⁻¹ * (2 * (natK d * finSum (fun i => (a i) ^ 2) - (finSum a) ^ 2)) =
           natK d * finSum (fun i => (a i) ^ 2) - (finSum a) ^ 2 := by grind
    rw [← this]; exact hhalf
  have := (OrderedAdd.add_le_left_iff ((finSum a) ^ 2)).mp hsub
  grind

/-- Upper bound `∑ u_i^4 ≤ (∑ u_i^2)^2` in any ordered field. -/
theorem sumPow4_le_normSq_sq {d : Nat} (u : Fin d → K) :
    sumPow4 u ≤ (normSq u) ^ 2 := by
  unfold sumPow4 normSq
  rw [finSum_sq_eq_finSum2]
  have hdiff : 0 ≤ finSum2 (fun i j : Fin d => if i = j then (0 : K) else (u i) ^ 2 * (u j) ^ 2) := by
    unfold finSum2
    apply finSum_nonneg; intro i
    apply finSum_nonneg; intro j
    by_cases hij : i = j
    · simp only [hij, ↓reduceIte]; exact Std.IsPreorder.le_refl 0
    · simp only [hij, ↓reduceIte]; exact mul_nonneg_of (sq_nonneg_of (u i)) (sq_nonneg_of (u j))
  have heq : finSum2 (fun i j : Fin d => (u i) ^ 2 * (u j) ^ 2) - finSum (fun i => (u i) ^ 4) =
      finSum2 (fun i j : Fin d => if i = j then (0 : K) else (u i) ^ 2 * (u j) ^ 2) := by
    unfold finSum2
    rw [← finSum_sub]
    apply finSum_congr; intro i
    have hdiag : (u i) ^ 4 = finSum (fun j : Fin d => if j = i then (u i) ^ 2 * (u j) ^ 2 else 0) := by
      rw [finSum_ite_eq i (fun j => (u i) ^ 2 * (u j) ^ 2)]; grind
    rw [hdiag, ← finSum_sub]
    apply finSum_congr; intro j
    by_cases hij : i = j
    · subst hij; simp only [↓reduceIte]; grind
    · have hji : j ≠ i := fun h => hij h.symm
      simp only [hij, hji, ↓reduceIte]; grind
  rw [← heq] at hdiff
  have := (OrderedAdd.add_le_left_iff (finSum (fun i => (u i) ^ 4))).mp hdiff
  grind

end OrderedFieldLemmas

/-! ### Part 2: Exact Spherical t-Design Group Polynomial / Moment Isotropy -/

section DesignTheory
variable {K : Type} [Field K]

/-- Directional 2nd, 4th, and 6th moment forms associated to symmetric tensors `T2`, `T4`, `T6`. -/
def moment2 {d : Nat} (T : Fin d → Fin d → K) (u : Fin d → K) : K :=
  finSum (fun i => finSum (fun j => T i j * u i * u j))

def moment4 {d : Nat} (T : Fin d → Fin d → Fin d → Fin d → K) (u : Fin d → K) : K :=
  finSum (fun i => finSum (fun j => finSum (fun k => finSum (fun l =>
    T i j k l * u i * u j * u k * u l))))

def moment6 {d : Nat} (T : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K) (u : Fin d → K) : K :=
  finSum (fun i1 => finSum (fun i2 => finSum (fun i3 =>
    finSum (fun i4 => finSum (fun i5 => finSum (fun i6 =>
      T i1 i2 i3 i4 i5 i6 * u i1 * u i2 * u i3 * u i4 * u i5 * u i6))))))

/-- Total symmetry predicates for 2-, 4-, and 6-tensors. -/
def Sym2 {d : Nat} (T : Fin d → Fin d → K) : Prop :=
  ∀ i j, T i j = T j i

def Sym4 {d : Nat} (T : Fin d → Fin d → Fin d → Fin d → K) : Prop :=
  (∀ i j k l, T i j k l = T j i k l) ∧
  (∀ i j k l, T i j k l = T i k j l) ∧
  (∀ i j k l, T i j k l = T i j l k)

def Sym6 {d : Nat} (T : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K) : Prop :=
  (∀ a b c e f g, T a b c e f g = T b a c e f g) ∧
  (∀ a b c e f g, T a b c e f g = T a c b e f g) ∧
  (∀ a b c e f g, T a b c e f g = T a b e c f g) ∧
  (∀ a b c e f g, T a b c e f g = T a b c f e g) ∧
  (∀ a b c e f g, T a b c e f g = T a b c e g f)

/-- Even-multiplicity support conditions. -/
def EvenMult2 {d : Nat} (T : Fin d → Fin d → K) : Prop :=
  ∀ i j, i ≠ j → T i j = 0

def EvenMult4 {d : Nat} (T : Fin d → Fin d → Fin d → Fin d → K) : Prop :=
  ∀ i j k l,
    (¬ ((i = j ∧ k = l) ∨ (i = k ∧ j = l) ∨ (i = l ∧ j = k))) → T i j k l = 0

def hasOddMult6 {d : Nat} (i1 i2 i3 i4 i5 i6 : Fin d) : Prop :=
  ∃ a : Fin d,
    ((if i1 = a then 1 else 0) + (if i2 = a then 1 else 0) + (if i3 = a then 1 else 0) +
     (if i4 = a then 1 else 0) + (if i5 = a then 1 else 0) + (if i6 = a then 1 else 0)) % 2 = 1

def EvenMult6 {d : Nat} (T : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K) : Prop :=
  ∀ i1 i2 i3 i4 i5 i6, hasOddMult6 i1 i2 i3 i4 i5 i6 → T i1 i2 i3 i4 i5 i6 = 0

/-- 1-, 2-, and 3-transitive coordinate invariance on even-multiplicity index patterns. -/
def Trans1On2 {d : Nat} (T : Fin d → Fin d → K) : Prop :=
  ∀ i j, T i i = T j j

def Trans2On4 {d : Nat} (T : Fin d → Fin d → Fin d → Fin d → K) : Prop :=
  (∀ i j, T i i i i = T j j j j) ∧
  (∀ i j i' j', i ≠ j → i' ≠ j' → T i i j j = T i' i' j' j')

def Trans3On6 {d : Nat} (T : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K) : Prop :=
  (∀ i j, T i i i i i i = T j j j j j j) ∧
  (∀ i j i' j', i ≠ j → i' ≠ j' → T i i i i j j = T i' i' i' i' j' j') ∧
  (∀ i j k i' j' k', i ≠ j → i ≠ k → j ≠ k → i' ≠ j' → i' ≠ k' → j' ≠ k' →
    T i i j j k k = T i' i' j' j' k' k')

def signVal (b : Bool) : K := if b then (-1 : K) else 1

theorem signVal_mul_neg [IsCharP K 0] {a : K} (h : (-1 : K) * a = a) : a = 0 :=
  eq_zero_of_mul_nat_eq_zero 2 (by omega) (by grind)

theorem signVal_xor (b1 b2 : Bool) :
    signVal (K := K) b1 * signVal b2 = signVal (xor b1 b2) := by
  cases b1 <;> cases b2 <;> simp [signVal] <;> grind

/-- Step 2 Reduction (Degree 2): EvenMult2 + Trans1On2 => `moment2 T u = c * normSq u`. -/
theorem moment2_of_even_trans {d : Nat} (hd : 0 < d) (T : Fin d → Fin d → K)
    (he : EvenMult2 T) (ht : Trans1On2 T) (u : Fin d → K) :
    moment2 T u = T ⟨0, hd⟩ ⟨0, hd⟩ * normSq u := by
  unfold moment2 normSq
  rw [← finSum_const_mul]
  apply finSum_congr; intro i
  have hinner : finSum (fun j => T i j * u i * u j) =
      finSum (fun j => if j = i then T i j * u i * u j else 0) := by
    apply finSum_congr; intro j
    by_cases hij : j = i
    · simp only [hij, ↓reduceIte]
    · have hne : i ≠ j := fun h => hij h.symm
      simp only [hij, ↓reduceIte, he i j hne]; grind
  rw [hinner, finSum_ite_eq i (fun j => T i j * u i * u j), ht i ⟨0, hd⟩]
  grind

/-- Step 2 Reduction (Degree 4): Sym4 + EvenMult4 + Trans2On4 => `moment4 T u = 3*B*normSq^2 + (A - 3*B)*sumPow4`. -/
theorem moment4_of_even_trans {d : Nat} (hd : 1 < d)
    (T : Fin d → Fin d → Fin d → Fin d → K)
    (hs : Sym4 T) (he : EvenMult4 T) (ht : Trans2On4 T) (u : Fin d → K) :
    let i0 : Fin d := ⟨0, by omega⟩
    let i1 : Fin d := ⟨1, hd⟩
    let A : K := T i0 i0 i0 i0
    let B : K := T i0 i0 i1 i1
    moment4 T u = 3 * B * (normSq u) ^ 2 + (A - 3 * B) * sumPow4 u := by
  intro i0 i1 A B
  have h01 : i0 ≠ i1 := by intro h; have := congrArg Fin.val h; simp [i0, i1] at this
  have hsym_swap : ∀ a b, T a b a b = T a a b b ∧ T a b b a = T a a b b := by
    intro a b
    exact ⟨hs.2.1 a b a b, (hs.2.2 a b b a).trans (hs.2.1 a b a b)⟩
  have h_inner : ∀ i : Fin d,
      finSum (fun j => finSum (fun k => finSum (fun l => T i j k l * u i * u j * u k * u l))) =
      (A - 3 * B) * (u i) ^ 4 + 3 * B * ((u i) ^ 2 * normSq u) := by
    intro i
    have hj : ∀ j : Fin d,
        finSum (fun k => finSum (fun l => T i j k l * u i * u j * u k * u l)) =
        if j = i then (A - B) * (u i) ^ 4 + B * ((u i) ^ 2 * normSq u)
        else 2 * B * ((u i) ^ 2 * (u j) ^ 2) := by
      intro j
      by_cases hji : j = i
      · subst j
        simp only [↓reduceIte]
        have hk : ∀ k : Fin d,
            finSum (fun l => T i i k l * u i * u i * u k * u l) =
            (if k = i then A - B else 0) * (u i) ^ 4 + B * ((u i) ^ 2 * (u k) ^ 2) := by
          intro k
          have hl : finSum (fun l => T i i k l * u i * u i * u k * u l) =
              finSum (fun l => if l = k then T i i k l * u i * u i * u k * u l else 0) := by
            apply finSum_congr; intro l
            by_cases hlk : l = k
            · simp only [hlk, ↓reduceIte]
            · have hzero : T i i k l = 0 := by
                apply he i i k l
                intro hpat
                rcases hpat with ⟨_, h1⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩
                · exact hlk h1.symm
                · exact hlk (h2.symm.trans h1)
                · exact hlk (h1.symm.trans h2)
              simp only [hlk, ↓reduceIte, hzero]; grind
          rw [hl, finSum_ite_eq k (fun l => T i i k l * u i * u i * u k * u l)]
          by_cases hki : k = i
          · subst k; simp only [↓reduceIte, ht.1 i i0]; grind
          · simp only [hki, ↓reduceIte]
            rw [ht.2 i k i0 i1 (fun h => hki h.symm) h01]; grind
        rw [finSum_congr hk, finSum_add]
        have h1 : finSum (fun k : Fin d => (if k = i then A - B else 0) * (u i) ^ 4) =
            (A - B) * (u i) ^ 4 := by
          have : (fun k : Fin d => (if k = i then A - B else 0) * (u i) ^ 4) =
                 (fun k : Fin d => if k = i then (A - B) * (u i) ^ 4 else 0) := by
            funext k; by_cases h : k = i <;> simp [h]; grind
          rw [this, finSum_ite_eq i (fun _ => (A - B) * (u i) ^ 4)]
        have h2 : finSum (fun k : Fin d => B * ((u i) ^ 2 * (u k) ^ 2)) =
            B * ((u i) ^ 2 * normSq u) := by
          unfold normSq
          have : (fun k : Fin d => B * ((u i) ^ 2 * (u k) ^ 2)) =
                 (fun k : Fin d => (B * (u i) ^ 2) * (u k) ^ 2) := by funext k; grind
          rw [this, finSum_const_mul]; grind
        rw [h1, h2]
      · simp only [hji, ↓reduceIte]
        have hk : ∀ k : Fin d,
            finSum (fun l => T i j k l * u i * u j * u k * u l) =
            (if k = i then B * ((u i) ^ 2 * (u j) ^ 2) else 0) +
            (if k = j then B * ((u i) ^ 2 * (u j) ^ 2) else 0) := by
          intro k
          by_cases hki : k = i
          · subst k
            have hne : i ≠ j := fun h => hji h.symm
            simp only [↓reduceIte, hne]
            have hl : finSum (fun l => T i j i l * u i * u j * u i * u l) =
                finSum (fun l => if l = j then T i j i l * u i * u j * u i * u l else 0) := by
              apply finSum_congr; intro l
              by_cases hlj : l = j
              · simp only [hlj, ↓reduceIte]
              · have hzero : T i j i l = 0 := by
                  apply he i j i l
                  intro hpat
                  rcases hpat with ⟨h1, _⟩ | ⟨_, h2⟩ | ⟨h1, h2⟩
                  · exact hne h1
                  · exact hlj h2.symm
                  · exact hne h2.symm
                simp only [hlj, ↓reduceIte, hzero]; grind
            rw [hl, finSum_ite_eq j (fun l => T i j i l * u i * u j * u i * u l),
                (hsym_swap i j).1, ht.2 i j i0 i1 hne h01]
            grind
          · by_cases hkj : k = j
            · subst k
              simp only [hki, ↓reduceIte]
              have hl : finSum (fun l => T i j j l * u i * u j * u j * u l) =
                  finSum (fun l => if l = i then T i j j l * u i * u j * u j * u l else 0) := by
                apply finSum_congr; intro l
                by_cases hli : l = i
                · simp only [hli, ↓reduceIte]
                · have hzero : T i j j l = 0 := by
                    apply he i j j l
                    intro hpat
                    rcases hpat with ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩
                    · exact hki h1.symm
                    · exact hki h1.symm
                    · exact hli h1.symm
                  simp only [hli, ↓reduceIte, hzero]; grind
              rw [hl, finSum_ite_eq i (fun l => T i j j l * u i * u j * u j * u l),
                  (hsym_swap i j).2, ht.2 i j i0 i1 (fun h => hki h.symm) h01]
              grind
            · simp only [hki, hkj, ↓reduceIte]
              have hl : finSum (fun l => T i j k l * u i * u j * u k * u l) = 0 := by
                rw [finSum_congr (g := fun _ => 0)]
                · exact finSum_zero
                · intro l
                  have hzero : T i j k l = 0 := by
                    apply he i j k l
                    intro hpat
                    rcases hpat with ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨_, h2⟩
                    · exact hji h1.symm
                    · exact hki h1.symm
                    · exact hkj h2.symm
                  rw [hzero]; grind
              rw [hl]; grind
        rw [finSum_congr hk, finSum_add,
            finSum_ite_eq i (fun _ => B * ((u i) ^ 2 * (u j) ^ 2)),
            finSum_ite_eq j (fun _ => B * ((u i) ^ 2 * (u j) ^ 2))]
        grind
    rw [finSum_congr hj]
    have hrewrite : (fun j : Fin d =>
        if j = i then (A - B) * (u i) ^ 4 + B * ((u i) ^ 2 * normSq u)
        else 2 * B * ((u i) ^ 2 * (u j) ^ 2)) =
        (fun j : Fin d =>
          (if j = i then (A - 3 * B) * (u i) ^ 4 + B * ((u i) ^ 2 * normSq u) else 0) +
          2 * B * ((u i) ^ 2 * (u j) ^ 2)) := by
      funext j
      by_cases hji : j = i
      · subst j; simp only [↓reduceIte]; grind
      · simp only [hji, ↓reduceIte]; grind
    rw [hrewrite, finSum_add,
        finSum_ite_eq i (fun _ => (A - 3 * B) * (u i) ^ 4 + B * ((u i) ^ 2 * normSq u))]
    have hsum2 : finSum (fun j : Fin d => 2 * B * ((u i) ^ 2 * (u j) ^ 2)) =
        2 * B * ((u i) ^ 2 * normSq u) := by
      unfold normSq
      have : (fun j : Fin d => 2 * B * ((u i) ^ 2 * (u j) ^ 2)) =
             (fun j : Fin d => (2 * B * (u i) ^ 2) * (u j) ^ 2) := by funext j; grind
      rw [this, finSum_const_mul]; grind
    rw [hsum2]; grind
  unfold moment4
  rw [finSum_congr h_inner, finSum_add, finSum_const_mul]
  have hsum_norm : finSum (fun i : Fin d => 3 * B * ((u i) ^ 2 * normSq u)) =
      3 * B * (normSq u) ^ 2 := by
    rw [finSum_const_mul, finSum_mul_const]
    unfold normSq; grind
  rw [hsum_norm]
  unfold sumPow4
  grind

/-- Helper: if a 6-tuple `(a1..a6)` has an odd-multiplicity entry, NO perfect matching holds! -/
theorem oddMult6_kills_match {d : Nat} {a1 a2 a3 a4 a5 a6 : Fin d}
    (hodd : hasOddMult6 a1 a2 a3 a4 a5 a6)
    (h : a1 = a2 ∧ a3 = a4 ∧ a5 = a6) : False := by
  rcases hodd with ⟨a, ha⟩
  rcases h with ⟨h12, h34, h56⟩
  subst h12; subst h34; subst h56
  omega

/-- Helper: symmetry of `hasOddMult6` under any permutation of its 6 arguments (count is addition-commutative!). -/
theorem oddMult6_perm {d : Nat} {a1 a2 a3 a4 a5 a6 b1 b2 b3 b4 b5 b6 : Fin d}
    (hodd : hasOddMult6 a1 a2 a3 a4 a5 a6)
    (hcnt : ∀ a : Fin d,
      (if a1 = a then 1 else 0) + (if a2 = a then 1 else 0) + (if a3 = a then 1 else 0) +
      (if a4 = a then 1 else 0) + (if a5 = a then 1 else 0) + (if a6 = a then 1 else 0) =
      (if b1 = a then 1 else 0) + (if b2 = a then 1 else 0) + (if b3 = a then 1 else 0) +
      (if b4 = a then 1 else 0) + (if b5 = a then 1 else 0) + (if b6 = a then 1 else 0)) :
    hasOddMult6 b1 b2 b3 b4 b5 b6 := by
  rcases hodd with ⟨a, ha⟩
  exact ⟨a, by rw [← hcnt a]; exact ha⟩

/-- Indicator atoms and combinatorial basis polynomials for exact degree-6 tensor reduction. -/
def eqI {d : Nat} (x y : Fin d) : K := if x = y then 1 else 0
def eq4 {d : Nat} (w x y z : Fin d) : K := eqI w x * eqI x y * eqI y z

def pMatch6 {d : Nat} (a1 a2 a3 a4 a5 a6 : Fin d) : K :=
  eqI a1 a2 * eqI a3 a4 * eqI a5 a6 +
  eqI a1 a2 * eqI a3 a5 * eqI a4 a6 +
  eqI a1 a2 * eqI a3 a6 * eqI a4 a5 +
  eqI a1 a3 * eqI a2 a4 * eqI a5 a6 +
  eqI a1 a3 * eqI a2 a5 * eqI a4 a6 +
  eqI a1 a3 * eqI a2 a6 * eqI a4 a5 +
  eqI a1 a4 * eqI a2 a3 * eqI a5 a6 +
  eqI a1 a4 * eqI a2 a5 * eqI a3 a6 +
  eqI a1 a4 * eqI a2 a6 * eqI a3 a5 +
  eqI a1 a5 * eqI a2 a3 * eqI a4 a6 +
  eqI a1 a5 * eqI a2 a4 * eqI a3 a6 +
  eqI a1 a5 * eqI a2 a6 * eqI a3 a4 +
  eqI a1 a6 * eqI a2 a3 * eqI a4 a5 +
  eqI a1 a6 * eqI a2 a4 * eqI a3 a5 +
  eqI a1 a6 * eqI a2 a5 * eqI a3 a4

def p42_6 {d : Nat} (a1 a2 a3 a4 a5 a6 : Fin d) : K :=
  eqI a1 a2 * eq4 a3 a4 a5 a6 +
  eqI a1 a3 * eq4 a2 a4 a5 a6 +
  eqI a1 a4 * eq4 a2 a3 a5 a6 +
  eqI a1 a5 * eq4 a2 a3 a4 a6 +
  eqI a1 a6 * eq4 a2 a3 a4 a5 +
  eqI a2 a3 * eq4 a1 a4 a5 a6 +
  eqI a2 a4 * eq4 a1 a3 a5 a6 +
  eqI a2 a5 * eq4 a1 a3 a4 a6 +
  eqI a2 a6 * eq4 a1 a3 a4 a5 +
  eqI a3 a4 * eq4 a1 a2 a5 a6 +
  eqI a3 a5 * eq4 a1 a2 a4 a6 +
  eqI a3 a6 * eq4 a1 a2 a4 a5 +
  eqI a4 a5 * eq4 a1 a2 a3 a6 +
  eqI a4 a6 * eq4 a1 a2 a3 a5 +
  eqI a5 a6 * eq4 a1 a2 a3 a4

def p6_6 {d : Nat} (a1 a2 a3 a4 a5 a6 : Fin d) : K :=
  eqI a1 a2 * eqI a2 a3 * eqI a3 a4 * eqI a4 a5 * eqI a5 a6

private theorem eqI_comm_k {d : Nat} (x y : Fin d) : eqI (K := K) x y = eqI (K := K) y x := by
  dsimp only [eqI]; by_cases h : x = y <;> simp [h, Ne.symm]

private theorem eq4_char_k {d : Nat} (a b c e : Fin d) :
    eq4 (K := K) a b c e = if (a = b ∧ b = c ∧ c = e) then (1 : K) else 0 := by
  dsimp only [eq4, eqI]
  by_cases h1 : a = b
  · by_cases h2 : b = c
    · by_cases h3 : c = e
      · simp only [h1, h2, h3, and_self, ↓reduceIte]; rw [Semiring.mul_one, Semiring.mul_one]
      · simp only [h1, h2, h3, and_false, ↓reduceIte]; exact Semiring.mul_zero _
    · simp only [h1, h2, false_and, and_false, ↓reduceIte]; rw [Semiring.mul_zero, Semiring.zero_mul]
  · simp only [h1, false_and, ↓reduceIte]; rw [Semiring.zero_mul, Semiring.zero_mul]

private theorem eq4_sym_k {d : Nat} (w x y z : Fin d) :
    eq4 (K := K) w x y z = eq4 x w y z ∧
    eq4 (K := K) w x y z = eq4 w y x z ∧
    eq4 (K := K) w x y z = eq4 w x z y := by
  rw [eq4_char_k w x y z, eq4_char_k x w y z, eq4_char_k w y x z, eq4_char_k w x z y]
  refine ⟨?_, ?_, ?_⟩
  · have hiff : (w = x ∧ x = y ∧ y = z) ↔ (x = w ∧ w = y ∧ y = z) := by
      constructor <;> (rintro ⟨rfl, rfl, rfl⟩; exact ⟨rfl, rfl, rfl⟩)
    simp only [hiff]
  · have hiff : (w = x ∧ x = y ∧ y = z) ↔ (w = y ∧ y = x ∧ x = z) := by
      constructor <;> (rintro ⟨rfl, rfl, rfl⟩; exact ⟨rfl, rfl, rfl⟩)
    simp only [hiff]
  · have hiff : (w = x ∧ x = y ∧ y = z) ↔ (w = x ∧ x = z ∧ z = y) := by
      constructor <;> (rintro ⟨rfl, rfl, rfl⟩; exact ⟨rfl, rfl, rfl⟩)
    simp only [hiff]

private theorem p6_char_k {d : Nat} (a1 a2 a3 a4 a5 a6 : Fin d) :
    p6_6 (K := K) a1 a2 a3 a4 a5 a6 =
    if (a1 = a2 ∧ a2 = a3 ∧ a3 = a4 ∧ a4 = a5 ∧ a5 = a6) then (1 : K) else 0 := by
  dsimp only [p6_6, eqI]
  by_cases h1 : a1 = a2
  · by_cases h2 : a2 = a3
    · by_cases h3 : a3 = a4
      · by_cases h4 : a4 = a5
        · by_cases h5 : a5 = a6
          · simp only [h1, h2, h3, h4, h5, and_self, ↓reduceIte]
            rw [Semiring.mul_one, Semiring.mul_one, Semiring.mul_one, Semiring.mul_one]
          · simp only [h1, h2, h3, h4, h5, and_false, ↓reduceIte]; exact Semiring.mul_zero _
        · simp only [h1, h2, h3, h4, false_and, and_false, ↓reduceIte]
          rw [Semiring.mul_zero, Semiring.zero_mul]
      · simp only [h1, h2, h3, false_and, and_false, ↓reduceIte]
        rw [Semiring.mul_zero, Semiring.zero_mul, Semiring.zero_mul]
    · simp only [h1, h2, false_and, and_false, ↓reduceIte]
      rw [Semiring.mul_zero, Semiring.zero_mul, Semiring.zero_mul, Semiring.zero_mul]
  · simp only [h1, false_and, ↓reduceIte]
    rw [Semiring.zero_mul, Semiring.zero_mul, Semiring.zero_mul, Semiring.zero_mul]

private theorem odd_kills_basis6 {d : Nat} (a1 a2 a3 a4 a5 a6 : Fin d)
    (hodd : hasOddMult6 a1 a2 a3 a4 a5 a6) :
    pMatch6 (K := K) a1 a2 a3 a4 a5 a6 = 0 ∧
    p42_6 (K := K) a1 a2 a3 a4 a5 a6 = 0 ∧
    p6_6 (K := K) a1 a2 a3 a4 a5 a6 = 0 := by
  have m0 : ∀ x1 x2 x3 x4 x5 x6 : Fin d,
      hasOddMult6 x1 x2 x3 x4 x5 x6 → eqI (K := K) x1 x2 * eqI x3 x4 * eqI x5 x6 = 0 := by
    intro x1 x2 x3 x4 x5 x6 ho
    dsimp only [eqI]
    by_cases h1 : x1 = x2 <;> by_cases h2 : x3 = x4 <;> by_cases h3 : x5 = x6
    · exact False.elim (oddMult6_kills_match ho ⟨h1, h2, h3⟩)
    all_goals (simp [h1, h2, h3]; grind)
  have q0 : ∀ x1 x2 x3 x4 x5 x6 : Fin d,
      hasOddMult6 x1 x2 x3 x4 x5 x6 → eqI (K := K) x1 x2 * eq4 x3 x4 x5 x6 = 0 := by
    intro x1 x2 x3 x4 x5 x6 ho
    rw [eq4_char_k]; dsimp only [eqI]
    by_cases h1 : x1 = x2
    · by_cases h2 : x3 = x4 ∧ x4 = x5 ∧ x5 = x6
      · exact False.elim (oddMult6_kills_match ho ⟨h1, h2.1, h2.2.2⟩)
      · simp only [h1, h2, ↓reduceIte]; exact Semiring.mul_zero _
    · simp only [h1, ↓reduceIte]; exact Semiring.zero_mul _
  refine ⟨?_, ?_, ?_⟩
  · unfold pMatch6
    have z1 := m0 a1 a2 a3 a4 a5 a6 hodd
    have z2 := m0 a1 a2 a3 a5 a4 a6 (oddMult6_perm hodd (fun a => by omega))
    have z3 := m0 a1 a2 a3 a6 a4 a5 (oddMult6_perm hodd (fun a => by omega))
    have z4 := m0 a1 a3 a2 a4 a5 a6 (oddMult6_perm hodd (fun a => by omega))
    have z5 := m0 a1 a3 a2 a5 a4 a6 (oddMult6_perm hodd (fun a => by omega))
    have z6 := m0 a1 a3 a2 a6 a4 a5 (oddMult6_perm hodd (fun a => by omega))
    have z7 := m0 a1 a4 a2 a3 a5 a6 (oddMult6_perm hodd (fun a => by omega))
    have z8 := m0 a1 a4 a2 a5 a3 a6 (oddMult6_perm hodd (fun a => by omega))
    have z9 := m0 a1 a4 a2 a6 a3 a5 (oddMult6_perm hodd (fun a => by omega))
    have z10 := m0 a1 a5 a2 a3 a4 a6 (oddMult6_perm hodd (fun a => by omega))
    have z11 := m0 a1 a5 a2 a4 a3 a6 (oddMult6_perm hodd (fun a => by omega))
    have z12 := m0 a1 a5 a2 a6 a3 a4 (oddMult6_perm hodd (fun a => by omega))
    have z13 := m0 a1 a6 a2 a3 a4 a5 (oddMult6_perm hodd (fun a => by omega))
    have z14 := m0 a1 a6 a2 a4 a3 a5 (oddMult6_perm hodd (fun a => by omega))
    have z15 := m0 a1 a6 a2 a5 a3 a4 (oddMult6_perm hodd (fun a => by omega))
    rw [z1, z2, z3, z4, z5, z6, z7, z8, z9, z10, z11, z12, z13, z14, z15]; grind
  · unfold p42_6
    have z1 := q0 a1 a2 a3 a4 a5 a6 hodd
    have z2 := q0 a1 a3 a2 a4 a5 a6 (oddMult6_perm hodd (fun a => by omega))
    have z3 := q0 a1 a4 a2 a3 a5 a6 (oddMult6_perm hodd (fun a => by omega))
    have z4 := q0 a1 a5 a2 a3 a4 a6 (oddMult6_perm hodd (fun a => by omega))
    have z5 := q0 a1 a6 a2 a3 a4 a5 (oddMult6_perm hodd (fun a => by omega))
    have z6 := q0 a2 a3 a1 a4 a5 a6 (oddMult6_perm hodd (fun a => by omega))
    have z7 := q0 a2 a4 a1 a3 a5 a6 (oddMult6_perm hodd (fun a => by omega))
    have z8 := q0 a2 a5 a1 a3 a4 a6 (oddMult6_perm hodd (fun a => by omega))
    have z9 := q0 a2 a6 a1 a3 a4 a5 (oddMult6_perm hodd (fun a => by omega))
    have z10 := q0 a3 a4 a1 a2 a5 a6 (oddMult6_perm hodd (fun a => by omega))
    have z11 := q0 a3 a5 a1 a2 a4 a6 (oddMult6_perm hodd (fun a => by omega))
    have z12 := q0 a3 a6 a1 a2 a4 a5 (oddMult6_perm hodd (fun a => by omega))
    have z13 := q0 a4 a5 a1 a2 a3 a6 (oddMult6_perm hodd (fun a => by omega))
    have z14 := q0 a4 a6 a1 a2 a3 a5 (oddMult6_perm hodd (fun a => by omega))
    have z15 := q0 a5 a6 a1 a2 a3 a4 (oddMult6_perm hodd (fun a => by omega))
    rw [z1, z2, z3, z4, z5, z6, z7, z8, z9, z10, z11, z12, z13, z14, z15]; grind
  · rw [p6_char_k]
    by_cases h : a1 = a2 ∧ a2 = a3 ∧ a3 = a4 ∧ a4 = a5 ∧ a5 = a6
    · exact False.elim (oddMult6_kills_match hodd ⟨h.1, h.2.2.1, h.2.2.2.2⟩)
    · simp only [h, ↓reduceIte]

private theorem basis6_swaps {d : Nat} (a1 a2 a3 a4 a5 a6 : Fin d) :
    (pMatch6 (K := K) a1 a2 a3 a4 a5 a6 = pMatch6 a1 a3 a2 a4 a5 a6 ∧
     p42_6 (K := K) a1 a2 a3 a4 a5 a6 = p42_6 a1 a3 a2 a4 a5 a6 ∧
     p6_6 (K := K) a1 a2 a3 a4 a5 a6 = p6_6 a1 a3 a2 a4 a5 a6) ∧
    (pMatch6 (K := K) a1 a2 a3 a4 a5 a6 = pMatch6 a1 a2 a4 a3 a5 a6 ∧
     p42_6 (K := K) a1 a2 a3 a4 a5 a6 = p42_6 a1 a2 a4 a3 a5 a6 ∧
     p6_6 (K := K) a1 a2 a3 a4 a5 a6 = p6_6 a1 a2 a4 a3 a5 a6) ∧
    (pMatch6 (K := K) a1 a2 a3 a4 a5 a6 = pMatch6 a1 a2 a3 a5 a4 a6 ∧
     p42_6 (K := K) a1 a2 a3 a4 a5 a6 = p42_6 a1 a2 a3 a5 a4 a6 ∧
     p6_6 (K := K) a1 a2 a3 a4 a5 a6 = p6_6 a1 a2 a3 a5 a4 a6) ∧
    (pMatch6 (K := K) a1 a2 a3 a4 a5 a6 = pMatch6 a1 a2 a3 a4 a6 a5 ∧
     p42_6 (K := K) a1 a2 a3 a4 a5 a6 = p42_6 a1 a2 a3 a4 a6 a5 ∧
     p6_6 (K := K) a1 a2 a3 a4 a5 a6 = p6_6 a1 a2 a3 a4 a6 a5) := by
  refine ⟨⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩⟩
  · unfold pMatch6; have := eqI_comm_k (K := K) a2 a3; grind
  · unfold p42_6; have := eqI_comm_k (K := K) a2 a3
    have := (eq4_sym_k (K := K) a2 a3 a5 a6).1; have := (eq4_sym_k (K := K) a2 a3 a4 a6).1
    have := (eq4_sym_k (K := K) a2 a3 a4 a5).1; have := (eq4_sym_k (K := K) a1 a2 a3 a6).2.1
    have := (eq4_sym_k (K := K) a1 a2 a3 a5).2.1; have := (eq4_sym_k (K := K) a1 a2 a3 a4).2.1; grind
  · rw [p6_char_k, p6_char_k]
    have hiff : (a1 = a2 ∧ a2 = a3 ∧ a3 = a4 ∧ a4 = a5 ∧ a5 = a6) ↔
                (a1 = a3 ∧ a3 = a2 ∧ a2 = a4 ∧ a4 = a5 ∧ a5 = a6) := by
      constructor <;> (rintro ⟨rfl, rfl, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, rfl, rfl, rfl⟩)
    simp only [hiff]
  · unfold pMatch6; have := eqI_comm_k (K := K) a3 a4; grind
  · unfold p42_6; have := eqI_comm_k (K := K) a3 a4
    have := (eq4_sym_k (K := K) a3 a4 a5 a6).1; have := (eq4_sym_k (K := K) a2 a3 a4 a6).2.1
    have := (eq4_sym_k (K := K) a2 a3 a4 a5).2.1; have := (eq4_sym_k (K := K) a1 a3 a4 a6).2.1
    have := (eq4_sym_k (K := K) a1 a3 a4 a5).2.1; have := (eq4_sym_k (K := K) a1 a2 a3 a4).2.2; grind
  · rw [p6_char_k, p6_char_k]
    have hiff : (a1 = a2 ∧ a2 = a3 ∧ a3 = a4 ∧ a4 = a5 ∧ a5 = a6) ↔
                (a1 = a2 ∧ a2 = a4 ∧ a4 = a3 ∧ a3 = a5 ∧ a5 = a6) := by
      constructor <;> (rintro ⟨rfl, rfl, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, rfl, rfl, rfl⟩)
    simp only [hiff]
  · unfold pMatch6; have := eqI_comm_k (K := K) a4 a5; grind
  · unfold p42_6; have := eqI_comm_k (K := K) a4 a5
    have := (eq4_sym_k (K := K) a3 a4 a5 a6).2.1; have := (eq4_sym_k (K := K) a2 a4 a5 a6).2.1
    have := (eq4_sym_k (K := K) a2 a3 a4 a5).2.2; have := (eq4_sym_k (K := K) a1 a4 a5 a6).2.1
    have := (eq4_sym_k (K := K) a1 a3 a4 a5).2.2; have := (eq4_sym_k (K := K) a1 a2 a4 a5).2.2; grind
  · rw [p6_char_k, p6_char_k]
    have hiff : (a1 = a2 ∧ a2 = a3 ∧ a3 = a4 ∧ a4 = a5 ∧ a5 = a6) ↔
                (a1 = a2 ∧ a2 = a3 ∧ a3 = a5 ∧ a5 = a4 ∧ a4 = a6) := by
      constructor <;> (rintro ⟨rfl, rfl, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, rfl, rfl, rfl⟩)
    simp only [hiff]
  · unfold pMatch6; have := eqI_comm_k (K := K) a5 a6; grind
  · unfold p42_6; have := eqI_comm_k (K := K) a5 a6
    have := (eq4_sym_k (K := K) a3 a4 a5 a6).2.2; have := (eq4_sym_k (K := K) a2 a4 a5 a6).2.2
    have := (eq4_sym_k (K := K) a2 a3 a5 a6).2.2; have := (eq4_sym_k (K := K) a1 a4 a5 a6).2.2
    have := (eq4_sym_k (K := K) a1 a3 a5 a6).2.2; have := (eq4_sym_k (K := K) a1 a2 a5 a6).2.2; grind
  · rw [p6_char_k, p6_char_k]
    have hiff : (a1 = a2 ∧ a2 = a3 ∧ a3 = a4 ∧ a4 = a5 ∧ a5 = a6) ↔
                (a1 = a2 ∧ a2 = a3 ∧ a3 = a4 ∧ a4 = a6 ∧ a6 = a5) := by
      constructor <;> (rintro ⟨rfl, rfl, rfl, rfl, rfl⟩; exact ⟨rfl, rfl, rfl, rfl, rfl⟩)
    simp only [hiff]

private theorem sum_eqI_pair {d : Nat} (u : Fin d → K) (x : Fin d) :
    finSum (fun y : Fin d => eqI x y * u y) = u x := by
  have : (fun y : Fin d => eqI x y * u y) = (fun y : Fin d => if y = x then u y else 0) := by
    funext y; dsimp only [eqI]; by_cases h : x = y
    · subst y; simp; grind
    · have h' : y ≠ x := fun hy => h hy.symm; simp [h, h']; grind
  rw [this, finSum_ite_eq x u]

private theorem moment6_add {d : Nat} (F G : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K) (u : Fin d → K) :
    moment6 (fun a b c e f g => F a b c e f g + G a b c e f g) u = moment6 F u + moment6 G u := by
  unfold moment6
  have h6 : ∀ a b c e f, finSum (fun g => (F a b c e f g + G a b c e f g) * u a * u b * u c * u e * u f * u g) =
      finSum (fun g => F a b c e f g * u a * u b * u c * u e * u f * u g) +
      finSum (fun g => G a b c e f g * u a * u b * u c * u e * u f * u g) := by
    intro a b c e f; rw [← finSum_add]; apply finSum_congr; intro g; grind
  simp only [h6, finSum_add]

private theorem moment6_cmul {d : Nat} (c : K) (F : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K) (u : Fin d → K) :
    moment6 (fun a b e f g h => c * F a b e f g h) u = c * moment6 F u := by
  unfold moment6
  have h6 : ∀ a b e f g, finSum (fun h => (c * F a b e f g h) * u a * u b * u e * u f * u g * u h) =
      c * finSum (fun h => F a b e f g h * u a * u b * u e * u f * u g * u h) := by
    intro a b e f g; rw [← finSum_const_mul]; apply finSum_congr; intro h; grind
  simp only [h6, finSum_const_mul]

private theorem moment6_s12 {d : Nat} (F : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K) (u : Fin d → K) :
    moment6 (fun a1 a2 a3 a4 a5 a6 => F a2 a1 a3 a4 a5 a6) u = moment6 F u := by
  unfold moment6; rw [finSum_swap]
  apply finSum_congr; intro a1; apply finSum_congr; intro a2; apply finSum_congr; intro a3
  apply finSum_congr; intro a4; apply finSum_congr; intro a5; apply finSum_congr; intro a6; grind

private theorem moment6_s23 {d : Nat} (F : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K) (u : Fin d → K) :
    moment6 (fun a1 a2 a3 a4 a5 a6 => F a1 a3 a2 a4 a5 a6) u = moment6 F u := by
  unfold moment6; apply finSum_congr; intro a1; rw [finSum_swap]
  apply finSum_congr; intro a2; apply finSum_congr; intro a3
  apply finSum_congr; intro a4; apply finSum_congr; intro a5; apply finSum_congr; intro a6; grind

private theorem moment6_s34 {d : Nat} (F : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K) (u : Fin d → K) :
    moment6 (fun a1 a2 a3 a4 a5 a6 => F a1 a2 a4 a3 a5 a6) u = moment6 F u := by
  unfold moment6; apply finSum_congr; intro a1; apply finSum_congr; intro a2; rw [finSum_swap]
  apply finSum_congr; intro a3; apply finSum_congr; intro a4
  apply finSum_congr; intro a5; apply finSum_congr; intro a6; grind

private theorem moment6_s45 {d : Nat} (F : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K) (u : Fin d → K) :
    moment6 (fun a1 a2 a3 a4 a5 a6 => F a1 a2 a3 a5 a4 a6) u = moment6 F u := by
  unfold moment6; apply finSum_congr; intro a1; apply finSum_congr; intro a2; apply finSum_congr; intro a3
  rw [finSum_swap]; apply finSum_congr; intro a4; apply finSum_congr; intro a5; apply finSum_congr; intro a6; grind

private theorem moment6_s56 {d : Nat} (F : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K) (u : Fin d → K) :
    moment6 (fun a1 a2 a3 a4 a5 a6 => F a1 a2 a3 a4 a6 a5) u = moment6 F u := by
  unfold moment6; apply finSum_congr; intro a1; apply finSum_congr; intro a2; apply finSum_congr; intro a3
  apply finSum_congr; intro a4; rw [finSum_swap]; apply finSum_congr; intro a5; apply finSum_congr; intro a6; grind

private theorem moment6_match0 {d : Nat} (u : Fin d → K) :
    moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a2 * eqI a3 a4 * eqI a5 a6) u = (normSq u) ^ 3 := by
  unfold moment6
  have step6 : ∀ a1 a2 a3 a4 a5,
      finSum (fun a6 => (eqI a1 a2 * eqI a3 a4 * eqI a5 a6) * u a1 * u a2 * u a3 * u a4 * u a5 * u a6) =
      (eqI a1 a2 * eqI a3 a4 * u a1 * u a2 * u a3 * u a4 * u a5) * u a5 := by
    intro a1 a2 a3 a4 a5
    have : (fun a6 => (eqI a1 a2 * eqI a3 a4 * eqI a5 a6) * u a1 * u a2 * u a3 * u a4 * u a5 * u a6) =
           (fun a6 => (eqI a1 a2 * eqI a3 a4 * u a1 * u a2 * u a3 * u a4 * u a5) * (eqI a5 a6 * u a6)) := by
      funext a6; grind
    rw [this, finSum_const_mul, sum_eqI_pair]
  have step5 : ∀ a1 a2 a3 a4,
      finSum (fun a5 => (eqI a1 a2 * eqI a3 a4 * u a1 * u a2 * u a3 * u a4 * u a5) * u a5) =
      (eqI a1 a2 * eqI a3 a4 * u a1 * u a2 * u a3 * u a4) * normSq u := by
    intro a1 a2 a3 a4
    have : (fun a5 => (eqI a1 a2 * eqI a3 a4 * u a1 * u a2 * u a3 * u a4 * u a5) * u a5) =
           (fun a5 => (eqI a1 a2 * eqI a3 a4 * u a1 * u a2 * u a3 * u a4) * (u a5) ^ 2) := by
      funext a5; grind
    rw [this, finSum_const_mul]; rfl
  have step4 : ∀ a1 a2 a3,
      finSum (fun a4 => (eqI a1 a2 * eqI a3 a4 * u a1 * u a2 * u a3 * u a4) * normSq u) =
      (eqI a1 a2 * u a1 * u a2 * (u a3) ^ 2) * normSq u := by
    intro a1 a2 a3
    have : (fun a4 => (eqI a1 a2 * eqI a3 a4 * u a1 * u a2 * u a3 * u a4) * normSq u) =
           (fun a4 => (eqI a1 a2 * u a1 * u a2 * u a3 * normSq u) * (eqI a3 a4 * u a4)) := by
      funext a4; grind
    rw [this, finSum_const_mul, sum_eqI_pair]; grind
  have step3 : ∀ a1 a2,
      finSum (fun a3 => (eqI a1 a2 * u a1 * u a2 * (u a3) ^ 2) * normSq u) =
      (eqI a1 a2 * u a1 * u a2) * (normSq u) ^ 2 := by
    intro a1 a2
    have : (fun a3 => (eqI a1 a2 * u a1 * u a2 * (u a3) ^ 2) * normSq u) =
           (fun a3 => (eqI a1 a2 * u a1 * u a2 * normSq u) * (u a3) ^ 2) := by
      funext a3; grind
    rw [this, finSum_const_mul]
    change (eqI a1 a2 * u a1 * u a2 * normSq u) * normSq u = (eqI a1 a2 * u a1 * u a2) * (normSq u) ^ 2
    grind
  have step2 : ∀ a1,
      finSum (fun a2 => (eqI a1 a2 * u a1 * u a2) * (normSq u) ^ 2) =
      (u a1) ^ 2 * (normSq u) ^ 2 := by
    intro a1
    have : (fun a2 => (eqI a1 a2 * u a1 * u a2) * (normSq u) ^ 2) =
           (fun a2 => (u a1 * (normSq u) ^ 2) * (eqI a1 a2 * u a2)) := by
      funext a2; grind
    rw [this, finSum_const_mul, sum_eqI_pair]; grind
  simp only [step6, step5, step4, step3, step2, finSum_mul_const]
  change normSq u * (normSq u) ^ 2 = (normSq u) ^ 3; grind

private theorem moment6_42_0 {d : Nat} (u : Fin d → K) :
    moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a2 * eq4 a3 a4 a5 a6) u = normSq u * sumPow4 u := by
  unfold moment6 eq4
  have step6 : ∀ a1 a2 a3 a4 a5,
      finSum (fun a6 => (eqI a1 a2 * (eqI a3 a4 * eqI a4 a5 * eqI a5 a6)) * u a1 * u a2 * u a3 * u a4 * u a5 * u a6) =
      (eqI a1 a2 * eqI a3 a4 * eqI a4 a5 * u a1 * u a2 * u a3 * u a4) * (u a5) ^ 2 := by
    intro a1 a2 a3 a4 a5
    have : (fun a6 => (eqI a1 a2 * (eqI a3 a4 * eqI a4 a5 * eqI a5 a6)) * u a1 * u a2 * u a3 * u a4 * u a5 * u a6) =
           (fun a6 => (eqI a1 a2 * eqI a3 a4 * eqI a4 a5 * u a1 * u a2 * u a3 * u a4 * u a5) * (eqI a5 a6 * u a6)) := by
      funext a6; grind
    rw [this, finSum_const_mul, sum_eqI_pair]; grind
  have step5 : ∀ a1 a2 a3 a4,
      finSum (fun a5 => (eqI a1 a2 * eqI a3 a4 * eqI a4 a5 * u a1 * u a2 * u a3 * u a4) * (u a5) ^ 2) =
      (eqI a1 a2 * eqI a3 a4 * u a1 * u a2 * u a3) * (u a4) ^ 3 := by
    intro a1 a2 a3 a4
    have : (fun a5 => (eqI a1 a2 * eqI a3 a4 * eqI a4 a5 * u a1 * u a2 * u a3 * u a4) * (u a5) ^ 2) =
           (fun a5 => if a5 = a4 then (eqI a1 a2 * eqI a3 a4 * u a1 * u a2 * u a3 * u a4) * (u a5) ^ 2 else 0) := by
      funext a5; dsimp only [eqI]; by_cases h : a4 = a5
      · subst a5; simp; grind
      · have h' : a5 ≠ a4 := fun he => h he.symm; simp [h, h']; grind
    rw [this, finSum_ite_eq a4 (fun a5 => (eqI a1 a2 * eqI a3 a4 * u a1 * u a2 * u a3 * u a4) * (u a5) ^ 2)]; grind
  have step4 : ∀ a1 a2 a3,
      finSum (fun a4 => (eqI a1 a2 * eqI a3 a4 * u a1 * u a2 * u a3) * (u a4) ^ 3) =
      (eqI a1 a2 * u a1 * u a2) * (u a3) ^ 4 := by
    intro a1 a2 a3
    have : (fun a4 => (eqI a1 a2 * eqI a3 a4 * u a1 * u a2 * u a3) * (u a4) ^ 3) =
           (fun a4 => if a4 = a3 then (eqI a1 a2 * u a1 * u a2 * u a3) * (u a4) ^ 3 else 0) := by
      funext a4; dsimp only [eqI]; by_cases h : a3 = a4
      · subst a4; simp; grind
      · have h' : a4 ≠ a3 := fun he => h he.symm; simp [h, h']; grind
    rw [this, finSum_ite_eq a3 (fun a4 => (eqI a1 a2 * u a1 * u a2 * u a3) * (u a4) ^ 3)]; grind
  have step3 : ∀ a1 a2,
      finSum (fun a3 => (eqI a1 a2 * u a1 * u a2) * (u a3) ^ 4) =
      (eqI a1 a2 * u a1 * u a2) * sumPow4 u := by
    intro a1 a2; unfold sumPow4; rw [finSum_const_mul]
  have step2 : ∀ a1,
      finSum (fun a2 => (eqI a1 a2 * u a1 * u a2) * sumPow4 u) = (u a1) ^ 2 * sumPow4 u := by
    intro a1
    have : (fun a2 => (eqI a1 a2 * u a1 * u a2) * sumPow4 u) =
           (fun a2 => (u a1 * sumPow4 u) * (eqI a1 a2 * u a2)) := by funext a2; grind
    rw [this, finSum_const_mul, sum_eqI_pair]; grind
  simp only [step6, step5, step4, step3, step2, finSum_mul_const]; rfl

private theorem moment6_p6 {d : Nat} (u : Fin d → K) :
    moment6 (p6_6 (K := K)) u = sumPow6 u := by
  unfold moment6 p6_6
  have step6 : ∀ a1 a2 a3 a4 a5,
      finSum (fun a6 => (eqI a1 a2 * eqI a2 a3 * eqI a3 a4 * eqI a4 a5 * eqI a5 a6) * u a1 * u a2 * u a3 * u a4 * u a5 * u a6) =
      (eqI a1 a2 * eqI a2 a3 * eqI a3 a4 * eqI a4 a5 * u a1 * u a2 * u a3 * u a4) * (u a5) ^ 2 := by
    intro a1 a2 a3 a4 a5
    have : (fun a6 => (eqI a1 a2 * eqI a2 a3 * eqI a3 a4 * eqI a4 a5 * eqI a5 a6) * u a1 * u a2 * u a3 * u a4 * u a5 * u a6) =
           (fun a6 => (eqI a1 a2 * eqI a2 a3 * eqI a3 a4 * eqI a4 a5 * u a1 * u a2 * u a3 * u a4 * u a5) * (eqI a5 a6 * u a6)) := by
      funext a6; grind
    rw [this, finSum_const_mul, sum_eqI_pair]; grind
  have step5 : ∀ a1 a2 a3 a4,
      finSum (fun a5 => (eqI a1 a2 * eqI a2 a3 * eqI a3 a4 * eqI a4 a5 * u a1 * u a2 * u a3 * u a4) * (u a5) ^ 2) =
      (eqI a1 a2 * eqI a2 a3 * eqI a3 a4 * u a1 * u a2 * u a3) * (u a4) ^ 3 := by
    intro a1 a2 a3 a4
    have : (fun a5 => (eqI a1 a2 * eqI a2 a3 * eqI a3 a4 * eqI a4 a5 * u a1 * u a2 * u a3 * u a4) * (u a5) ^ 2) =
           (fun a5 => if a5 = a4 then (eqI a1 a2 * eqI a2 a3 * eqI a3 a4 * u a1 * u a2 * u a3 * u a4) * (u a5) ^ 2 else 0) := by
      funext a5; dsimp only [eqI]; by_cases h : a4 = a5
      · subst a5; simp; grind
      · have h' : a5 ≠ a4 := fun he => h he.symm; simp [h, h']; grind
    rw [this, finSum_ite_eq a4 (fun a5 => (eqI a1 a2 * eqI a2 a3 * eqI a3 a4 * u a1 * u a2 * u a3 * u a4) * (u a5) ^ 2)]; grind
  have step4 : ∀ a1 a2 a3,
      finSum (fun a4 => (eqI a1 a2 * eqI a2 a3 * eqI a3 a4 * u a1 * u a2 * u a3) * (u a4) ^ 3) =
      (eqI a1 a2 * eqI a2 a3 * u a1 * u a2) * (u a3) ^ 4 := by
    intro a1 a2 a3
    have : (fun a4 => (eqI a1 a2 * eqI a2 a3 * eqI a3 a4 * u a1 * u a2 * u a3) * (u a4) ^ 3) =
           (fun a4 => if a4 = a3 then (eqI a1 a2 * eqI a2 a3 * u a1 * u a2 * u a3) * (u a4) ^ 3 else 0) := by
      funext a4; dsimp only [eqI]; by_cases h : a3 = a4
      · subst a4; simp; grind
      · have h' : a4 ≠ a3 := fun he => h he.symm; simp [h, h']; grind
    rw [this, finSum_ite_eq a3 (fun a4 => (eqI a1 a2 * eqI a2 a3 * u a1 * u a2 * u a3) * (u a4) ^ 3)]; grind
  have step3 : ∀ a1 a2,
      finSum (fun a3 => (eqI a1 a2 * eqI a2 a3 * u a1 * u a2) * (u a3) ^ 4) =
      (eqI a1 a2 * u a1) * (u a2) ^ 5 := by
    intro a1 a2
    have : (fun a3 => (eqI a1 a2 * eqI a2 a3 * u a1 * u a2) * (u a3) ^ 4) =
           (fun a3 => if a3 = a2 then (eqI a1 a2 * u a1 * u a2) * (u a3) ^ 4 else 0) := by
      funext a3; dsimp only [eqI]; by_cases h : a2 = a3
      · subst a3; simp; grind
      · have h' : a3 ≠ a2 := fun he => h he.symm; simp [h, h']; grind
    rw [this, finSum_ite_eq a2 (fun a3 => (eqI a1 a2 * u a1 * u a2) * (u a3) ^ 4)]; grind
  have step2 : ∀ a1,
      finSum (fun a2 => (eqI a1 a2 * u a1) * (u a2) ^ 5) = (u a1) ^ 6 := by
    intro a1
    have : (fun a2 => (eqI a1 a2 * u a1) * (u a2) ^ 5) =
           (fun a2 => if a2 = a1 then u a1 * (u a2) ^ 5 else 0) := by
      funext a2; dsimp only [eqI]; by_cases h : a1 = a2
      · subst a2; simp; grind
      · have h' : a2 ≠ a1 := fun he => h he.symm; simp [h, h']; grind
    rw [this, finSum_ite_eq a1 (fun a2 => u a1 * (u a2) ^ 5)]; grind
  simp only [step6, step5, step4, step3, step2]; rfl

private theorem moment6_pMatch {d : Nat} (u : Fin d → K) :
    moment6 (pMatch6 (K := K)) u = 15 * (normSq u) ^ 3 := by
  unfold pMatch6
  repeat rw [moment6_add]
  have t1 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a2 * eqI a3 a4 * eqI a5 a6) u = (normSq u) ^ 3 := moment6_match0 u
  have t2 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a2 * eqI a3 a5 * eqI a4 a6) u = (normSq u) ^ 3 := by
    rw [moment6_s45 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a2 * eqI a3 a4 * eqI a5 a6) u]; exact t1
  have t3 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a2 * eqI a3 a6 * eqI a4 a5) u = (normSq u) ^ 3 := by
    rw [moment6_s56 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a2 * eqI a3 a5 * eqI a4 a6) u]; exact t2
  have t4 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a3 * eqI a2 a4 * eqI a5 a6) u = (normSq u) ^ 3 := by
    rw [moment6_s23 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a2 * eqI a3 a4 * eqI a5 a6) u]; exact t1
  have t5 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a3 * eqI a2 a5 * eqI a4 a6) u = (normSq u) ^ 3 := by
    rw [moment6_s23 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a2 * eqI a3 a5 * eqI a4 a6) u]; exact t2
  have t6 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a3 * eqI a2 a6 * eqI a4 a5) u = (normSq u) ^ 3 := by
    rw [moment6_s23 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a2 * eqI a3 a6 * eqI a4 a5) u]; exact t3
  have t7 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a4 * eqI a2 a3 * eqI a5 a6) u = (normSq u) ^ 3 := by
    rw [moment6_s34 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a3 * eqI a2 a4 * eqI a5 a6) u]; exact t4
  have t8 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a4 * eqI a2 a5 * eqI a3 a6) u = (normSq u) ^ 3 := by
    rw [moment6_s34 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a3 * eqI a2 a5 * eqI a4 a6) u]; exact t5
  have t9 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a4 * eqI a2 a6 * eqI a3 a5) u = (normSq u) ^ 3 := by
    rw [moment6_s34 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a3 * eqI a2 a6 * eqI a4 a5) u]; exact t6
  have t10 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a5 * eqI a2 a3 * eqI a4 a6) u = (normSq u) ^ 3 := by
    rw [moment6_s45 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a4 * eqI a2 a3 * eqI a5 a6) u]; exact t7
  have t11 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a5 * eqI a2 a4 * eqI a3 a6) u = (normSq u) ^ 3 := by
    rw [moment6_s45 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a4 * eqI a2 a5 * eqI a3 a6) u]; exact t8
  have t12 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a5 * eqI a2 a6 * eqI a3 a4) u = (normSq u) ^ 3 := by
    rw [moment6_s45 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a4 * eqI a2 a6 * eqI a3 a5) u]; exact t9
  have t13 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a6 * eqI a2 a3 * eqI a4 a5) u = (normSq u) ^ 3 := by
    rw [moment6_s56 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a5 * eqI a2 a3 * eqI a4 a6) u]; exact t10
  have t14 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a6 * eqI a2 a4 * eqI a3 a5) u = (normSq u) ^ 3 := by
    rw [moment6_s56 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a5 * eqI a2 a4 * eqI a3 a6) u]; exact t11
  have t15 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a6 * eqI a2 a5 * eqI a3 a4) u = (normSq u) ^ 3 := by
    rw [moment6_s56 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a5 * eqI a2 a6 * eqI a3 a4) u]; exact t12
  rw [t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15]; grind

private theorem moment6_p42 {d : Nat} (u : Fin d → K) :
    moment6 (p42_6 (K := K)) u = 15 * (normSq u * sumPow4 u) := by
  unfold p42_6
  repeat rw [moment6_add]
  have q1 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a2 * eq4 a3 a4 a5 a6) u = normSq u * sumPow4 u := moment6_42_0 u
  have q2 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a3 * eq4 a2 a4 a5 a6) u = normSq u * sumPow4 u := by
    rw [moment6_s23 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a2 * eq4 a3 a4 a5 a6) u]; exact q1
  have q3 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a4 * eq4 a2 a3 a5 a6) u = normSq u * sumPow4 u := by
    rw [moment6_s34 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a3 * eq4 a2 a4 a5 a6) u]; exact q2
  have q4 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a5 * eq4 a2 a3 a4 a6) u = normSq u * sumPow4 u := by
    rw [moment6_s45 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a4 * eq4 a2 a3 a5 a6) u]; exact q3
  have q5 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a6 * eq4 a2 a3 a4 a5) u = normSq u * sumPow4 u := by
    rw [moment6_s56 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a5 * eq4 a2 a3 a4 a6) u]; exact q4
  have q6 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a2 a3 * eq4 a1 a4 a5 a6) u = normSq u * sumPow4 u := by
    rw [moment6_s12 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a3 * eq4 a2 a4 a5 a6) u]; exact q2
  have q7 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a2 a4 * eq4 a1 a3 a5 a6) u = normSq u * sumPow4 u := by
    rw [moment6_s12 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a4 * eq4 a2 a3 a5 a6) u]; exact q3
  have q8 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a2 a5 * eq4 a1 a3 a4 a6) u = normSq u * sumPow4 u := by
    rw [moment6_s12 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a5 * eq4 a2 a3 a4 a6) u]; exact q4
  have q9 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a2 a6 * eq4 a1 a3 a4 a5) u = normSq u * sumPow4 u := by
    rw [moment6_s12 (fun a1 a2 a3 a4 a5 a6 => eqI a1 a6 * eq4 a2 a3 a4 a5) u]; exact q5
  have q10 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a3 a4 * eq4 a1 a2 a5 a6) u = normSq u * sumPow4 u := by
    rw [moment6_s23 (fun a1 a2 a3 a4 a5 a6 => eqI a2 a4 * eq4 a1 a3 a5 a6) u]; exact q7
  have q11 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a3 a5 * eq4 a1 a2 a4 a6) u = normSq u * sumPow4 u := by
    rw [moment6_s23 (fun a1 a2 a3 a4 a5 a6 => eqI a2 a5 * eq4 a1 a3 a4 a6) u]; exact q8
  have q12 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a3 a6 * eq4 a1 a2 a4 a5) u = normSq u * sumPow4 u := by
    rw [moment6_s23 (fun a1 a2 a3 a4 a5 a6 => eqI a2 a6 * eq4 a1 a3 a4 a5) u]; exact q9
  have q13 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a4 a5 * eq4 a1 a2 a3 a6) u = normSq u * sumPow4 u := by
    rw [moment6_s34 (fun a1 a2 a3 a4 a5 a6 => eqI a3 a5 * eq4 a1 a2 a4 a6) u]; exact q11
  have q14 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a4 a6 * eq4 a1 a2 a3 a5) u = normSq u * sumPow4 u := by
    rw [moment6_s34 (fun a1 a2 a3 a4 a5 a6 => eqI a3 a6 * eq4 a1 a2 a4 a5) u]; exact q12
  have q15 : moment6 (fun a1 a2 a3 a4 a5 a6 => eqI a5 a6 * eq4 a1 a2 a3 a4) u = normSq u * sumPow4 u := by
    rw [moment6_s45 (fun a1 a2 a3 a4 a5 a6 => eqI a4 a6 * eq4 a1 a2 a3 a5) u]; exact q14
  rw [q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15]; grind

/-- Step 2 Reduction (Degree 6): Sym6 + EvenMult6 + Trans3On6 =>
    `moment6 T u = 15*C*(normSq u)^3 + (15*B - 45*C)*(normSq u)*(sumPow4 u) + (A - 15*B + 30*C)*(sumPow6 u)`. -/
theorem moment6_of_even_trans {d : Nat} (hd : 2 < d)
    (T : Fin d → Fin d → Fin d → Fin d → Fin d → Fin d → K)
    (hs : Sym6 T) (he : EvenMult6 T) (ht : Trans3On6 T) (u : Fin d → K) :
    let i0 : Fin d := ⟨0, by omega⟩
    let i1 : Fin d := ⟨1, by omega⟩
    let i2 : Fin d := ⟨2, hd⟩
    let A : K := T i0 i0 i0 i0 i0 i0
    let B : K := T i0 i0 i0 i0 i1 i1
    let C : K := T i0 i0 i1 i1 i2 i2
    moment6 T u =
      15 * C * (normSq u) ^ 3 +
      (15 * B - 45 * C) * (normSq u) * (sumPow4 u) +
      (A - 15 * B + 30 * C) * (sumPow6 u) := by
  intro i0 i1 i2 A B C
  have h01 : i0 ≠ i1 := by intro h; have := congrArg Fin.val h; simp [i0, i1] at this
  have h02 : i0 ≠ i2 := by intro h; have := congrArg Fin.val h; simp [i0, i2] at this
  have h12 : i1 ≠ i2 := by intro h; have := congrArg Fin.val h; simp [i1, i2] at this
  let RHS (a1 a2 a3 a4 a5 a6 : Fin d) : K :=
    C * pMatch6 a1 a2 a3 a4 a5 a6 +
    (B - 3 * C) * p42_6 a1 a2 a3 a4 a5 a6 +
    (A - 15 * B + 30 * C) * p6_6 a1 a2 a3 a4 a5 a6
  have h12s := hs.1; have h23s := hs.2.1; have h34s := hs.2.2.1
  have h45s := hs.2.2.2.1; have h56s := hs.2.2.2.2
  have rhs_s23 : ∀ a1 a2 a3 a4 a5 a6, RHS a1 a2 a3 a4 a5 a6 = RHS a1 a3 a2 a4 a5 a6 := by
    intro a1 a2 a3 a4 a5 a6; dsimp only [RHS]
    have hsw := (basis6_swaps (K := K) a1 a2 a3 a4 a5 a6).1
    rw [hsw.1, hsw.2.1, hsw.2.2]
  have rhs_s34 : ∀ a1 a2 a3 a4 a5 a6, RHS a1 a2 a3 a4 a5 a6 = RHS a1 a2 a4 a3 a5 a6 := by
    intro a1 a2 a3 a4 a5 a6; dsimp only [RHS]
    have hsw := (basis6_swaps (K := K) a1 a2 a3 a4 a5 a6).2.1
    rw [hsw.1, hsw.2.1, hsw.2.2]
  have rhs_s45 : ∀ a1 a2 a3 a4 a5 a6, RHS a1 a2 a3 a4 a5 a6 = RHS a1 a2 a3 a5 a4 a6 := by
    intro a1 a2 a3 a4 a5 a6; dsimp only [RHS]
    have hsw := (basis6_swaps (K := K) a1 a2 a3 a4 a5 a6).2.2.1
    rw [hsw.1, hsw.2.1, hsw.2.2]
  have rhs_s56 : ∀ a1 a2 a3 a4 a5 a6, RHS a1 a2 a3 a4 a5 a6 = RHS a1 a2 a3 a4 a6 a5 := by
    intro a1 a2 a3 a4 a5 a6; dsimp only [RHS]
    have hsw := (basis6_swaps (K := K) a1 a2 a3 a4 a5 a6).2.2.2
    rw [hsw.1, hsw.2.1, hsw.2.2]
  have h_odd_kills_RHS : ∀ a1 a2 a3 a4 a5 a6 : Fin d,
      hasOddMult6 a1 a2 a3 a4 a5 a6 → RHS a1 a2 a3 a4 a5 a6 = 0 := by
    intro a1 a2 a3 a4 a5 a6 ho; dsimp only [RHS]
    have hk := odd_kills_basis6 (K := K) a1 a2 a3 a4 a5 a6 ho
    rw [hk.1, hk.2.1, hk.2.2]; grind
  have h_paired : ∀ x y z : Fin d, T x x y y z z = RHS x x y y z z := by
    intro x y z
    dsimp only [RHS, pMatch6, p42_6, p6_6, eq4, eqI]
    by_cases hxy : x = y
    · subst y
      by_cases hxz : x = z
      · subst z
        simp only [↓reduceIte]; rw [ht.1 x i0]; grind
      · simp only [↓reduceIte, hxz]; rw [ht.2.1 x z i0 i1 hxz h01]; grind
    · have hyx : y ≠ x := fun h => hxy h.symm
      by_cases hxz : x = z
      · subst z
        simp only [↓reduceIte, hxy, hyx]
        have hswap : T x x y y x x = T x x x x y y := by rw [h45s, h34s, h56s, h45s]
        rw [hswap, ht.2.1 x y i0 i1 hxy h01]; grind
      · by_cases hyz : y = z
        · subst z
          simp only [↓reduceIte, hxy]
          have hswap : T x x y y y y = T y y y y x x := by
            rw [h23s, h34s, h45s, h56s, h12s, h23s, h34s, h45s]
          rw [hswap, ht.2.1 y x i0 i1 hyx h01]; grind
        · simp only [↓reduceIte, hxy, hxz, hyz]
          rw [ht.2.2 x y z i0 i1 i2 hxy hxz hyz h01 h02 h12]; grind
  have h_pointwise : ∀ a1 a2 a3 a4 a5 a6 : Fin d, T a1 a2 a3 a4 a5 a6 = RHS a1 a2 a3 a4 a5 a6 := by
    intro a1 a2 a3 a4 a5 a6
    have h_when_12 : ∀ b1 b3 b4 b5 b6 : Fin d, T b1 b1 b3 b4 b5 b6 = RHS b1 b1 b3 b4 b5 b6 := by
      intro b1 b3 b4 b5 b6
      have h_when_1234 : ∀ c1 c3 c5 c6 : Fin d, T c1 c1 c3 c3 c5 c6 = RHS c1 c1 c3 c3 c5 c6 := by
        intro c1 c3 c5 c6
        by_cases h56 : c5 = c6
        · subst c6; exact h_paired c1 c3 c5
        · have hodd : hasOddMult6 c1 c1 c3 c3 c5 c6 := by
            refine ⟨c5, ?_⟩
            by_cases h1 : c1 = c5 <;> by_cases h3 : c3 = c5 <;> simp [h1, h3, Ne.symm h56]
          rw [he _ _ _ _ _ _ hodd, h_odd_kills_RHS _ _ _ _ _ _ hodd]
      by_cases h34 : b3 = b4
      · subst b4; exact h_when_1234 b1 b3 b5 b6
      · by_cases h35 : b3 = b5
        · subst b5; rw [h45s, rhs_s45]; exact h_when_1234 b1 b3 b4 b6
        · by_cases h36 : b3 = b6
          · subst b6; rw [h56s, h45s, rhs_s56, rhs_s45]; exact h_when_1234 b1 b3 b4 b5
          · have hodd : hasOddMult6 b1 b1 b3 b4 b5 b6 := by
              refine ⟨b3, ?_⟩
              by_cases h13 : b1 = b3 <;> simp [h13, Ne.symm h34, Ne.symm h35, Ne.symm h36]
            rw [he _ _ _ _ _ _ hodd, h_odd_kills_RHS _ _ _ _ _ _ hodd]
    by_cases h12 : a1 = a2
    · subst a2; exact h_when_12 a1 a3 a4 a5 a6
    · by_cases h13 : a1 = a3
      · subst a3; rw [h23s, rhs_s23]; exact h_when_12 a1 a2 a4 a5 a6
      · by_cases h14 : a1 = a4
        · subst a4; rw [h34s, h23s, rhs_s34, rhs_s23]; exact h_when_12 a1 a2 a3 a5 a6
        · by_cases h15 : a1 = a5
          · subst a5; rw [h45s, h34s, h23s, rhs_s45, rhs_s34, rhs_s23]; exact h_when_12 a1 a2 a3 a4 a6
          · by_cases h16 : a1 = a6
            · subst a6; rw [h56s, h45s, h34s, h23s, rhs_s56, rhs_s45, rhs_s34, rhs_s23]
              exact h_when_12 a1 a2 a3 a4 a5
            · have hodd : hasOddMult6 a1 a2 a3 a4 a5 a6 := by
                refine ⟨a1, ?_⟩
                simp [Ne.symm h12, Ne.symm h13, Ne.symm h14, Ne.symm h15, Ne.symm h16]
              rw [he _ _ _ _ _ _ hodd, h_odd_kills_RHS _ _ _ _ _ _ hodd]
  have hEq : moment6 T u = moment6 RHS u := by
    unfold moment6
    apply finSum_congr; intro a1; apply finSum_congr; intro a2; apply finSum_congr; intro a3
    apply finSum_congr; intro a4; apply finSum_congr; intro a5; apply finSum_congr; intro a6
    rw [h_pointwise]
  rw [hEq]
  dsimp only [RHS]
  rw [moment6_add, moment6_add, moment6_cmul, moment6_cmul, moment6_cmul,
      moment6_pMatch, moment6_p42, moment6_p6]
  grind

end DesignTheory

/-! ### Part 2B: Concrete Automorphisms & Exact Spherical t-Design Theorems for D_4, E_8, BW_16 -/

section ConcreteLattices
variable {K : Type} [Field K] [IsCharP K 0]

/-- Explicit Hadamard automorphism `H_4 / 2 ∈ Aut(D_4) = W(F_4)`. -/
def H4 (u : Fin 4 → K) : Fin 4 → K
  | ⟨0, _⟩ => (u 0 + u 1 + u 2 + u 3) / 2
  | ⟨1, _⟩ => (u 0 - u 1 + u 2 - u 3) / 2
  | ⟨2, _⟩ => (u 0 + u 1 - u 2 - u 3) / 2
  | ⟨3, _⟩ => (u 0 - u 1 - u 2 + u 3) / 2

theorem H4_orth (u : Fin 4 → K) : normSq (H4 u) = normSq u := by
  unfold normSq; rw [finSum_4, finSum_4]; dsimp only [H4]; grind

/-- Exact integer membership predicate for `2*D_4`: all coordinates even and sum ≡ 0 (mod 4). -/
def In2D4 (w : Fin 4 → Int) : Prop :=
  (∀ i : Fin 4, w i % 2 = 0) ∧ (w 0 + w 1 + w 2 + w 3) % 4 = 0

/-- Exact integer action of `H_4 / 2` on `2*D_4`. -/
def H4Int (w : Fin 4 → Int) : Fin 4 → Int
  | ⟨0, _⟩ => (w 0 + w 1 + w 2 + w 3) / 2
  | ⟨1, _⟩ => (w 0 - w 1 + w 2 - w 3) / 2
  | ⟨2, _⟩ => (w 0 + w 1 - w 2 - w 3) / 2
  | ⟨3, _⟩ => (w 0 - w 1 - w 2 + w 3) / 2

theorem H4Int_preserves_D4 (w : Fin 4 → Int) (hw : In2D4 w) : In2D4 (H4Int w) := by
  rcases hw with ⟨he, hsum⟩
  have h0 := he 0; have h1 := he 1; have h2 := he 2; have h3 := he 3
  constructor
  · intro ⟨v, hv⟩
    match v, hv with
    | 0, _ => dsimp only [H4Int]; omega
    | 1, _ => dsimp only [H4Int]; omega
    | 2, _ => dsimp only [H4Int]; omega
    | 3, _ => dsimp only [H4Int]; omega
  · dsimp only [H4Int]; omega

theorem H4Int_involutive (w : Fin 4 → Int) (hw : In2D4 w) : ∀ i : Fin 4, H4Int (H4Int w) i = w i := by
  rcases hw with ⟨he, hsum⟩
  have h0 := he 0; have h1 := he 1; have h2 := he 2; have h3 := he 3
  intro ⟨v, hv⟩
  match v, hv with
  | 0, _ => change H4Int (H4Int w) 0 = w 0; dsimp only [H4Int]; omega
  | 1, _ => change H4Int (H4Int w) 1 = w 1; dsimp only [H4Int]; omega
  | 2, _ => change H4Int (H4Int w) 2 = w 2; dsimp only [H4Int]; omega
  | 3, _ => change H4Int (H4Int w) 3 = w 3; dsimp only [H4Int]; omega

theorem signFlip_preserves_D4 (s : Fin 4 → Bool) (w : Fin 4 → Int) (hw : In2D4 w) :
    In2D4 (fun i => if s i then -w i else w i) := by
  rcases hw with ⟨he, hsum⟩
  have h0 := he 0; have h1 := he 1; have h2 := he 2; have h3 := he 3
  constructor
  · intro i; have hi := he i; cases s i <;> simp <;> omega
  · cases s 0 <;> cases s 1 <;> cases s 2 <;> cases s 3 <;> simp <;> omega

theorem swap_preserves_D4 (a b : Fin 4) (w : Fin 4 → Int) (hw : In2D4 w) :
    In2D4 (fun i => w (if i = a then b else if i = b then a else i)) := by
  rcases hw with ⟨he, hsum⟩
  constructor
  · intro i; exact he _
  · rcases a with ⟨av, ah⟩; rcases b with ⟨bv, bh⟩
    match av, ah, bv, bh with
    | 0, _, 0, _ => simp; omega
    | 0, _, 1, _ => simp; omega
    | 0, _, 2, _ => simp; omega
    | 0, _, 3, _ => simp; omega
    | 1, _, 0, _ => simp; omega
    | 1, _, 1, _ => simp; omega
    | 1, _, 2, _ => simp; omega
    | 1, _, 3, _ => simp; omega
    | 2, _, 0, _ => simp; omega
    | 2, _, 1, _ => simp; omega
    | 2, _, 2, _ => simp; omega
    | 2, _, 3, _ => simp; omega
    | 3, _, 0, _ => simp; omega
    | 3, _, 1, _ => simp; omega
    | 3, _, 2, _ => simp; omega
    | 3, _, 3, _ => simp; omega

/-- Explicit block-Hadamard automorphism `Q_{E8} = diag(H_4/2, H_4/2) ∈ W(E_8)`. -/
def QE8 (u : Fin 8 → K) : Fin 8 → K
  | ⟨0, _⟩ => (u 0 + u 1 + u 2 + u 3) / 2
  | ⟨1, _⟩ => (u 0 - u 1 + u 2 - u 3) / 2
  | ⟨2, _⟩ => (u 0 + u 1 - u 2 - u 3) / 2
  | ⟨3, _⟩ => (u 0 - u 1 - u 2 + u 3) / 2
  | ⟨4, _⟩ => (u 4 + u 5 + u 6 + u 7) / 2
  | ⟨5, _⟩ => (u 4 - u 5 + u 6 - u 7) / 2
  | ⟨6, _⟩ => (u 4 + u 5 - u 6 - u 7) / 2
  | ⟨7, _⟩ => (u 4 - u 5 - u 6 + u 7) / 2

theorem QE8_orth (u : Fin 8 → K) : normSq (QE8 u) = normSq u := by
  unfold normSq; rw [finSum_8, finSum_8]; dsimp only [QE8]; grind

/-- Exact membership predicate for `2*E_8`: all coords share parity mod 2 and sum ≡ 0 (mod 4). -/
def In2E8 (w : Fin 8 → Int) : Prop :=
  (∀ i : Fin 8, w i % 2 = w 0 % 2) ∧
  (w 0 + w 1 + w 2 + w 3 + w 4 + w 5 + w 6 + w 7) % 4 = 0

/-- Exact integer action of `Q_{E8}` on `2*E_8`. -/
def QE8Int (w : Fin 8 → Int) : Fin 8 → Int
  | ⟨0, _⟩ => (w 0 + w 1 + w 2 + w 3) / 2
  | ⟨1, _⟩ => (w 0 - w 1 + w 2 - w 3) / 2
  | ⟨2, _⟩ => (w 0 + w 1 - w 2 - w 3) / 2
  | ⟨3, _⟩ => (w 0 - w 1 - w 2 + w 3) / 2
  | ⟨4, _⟩ => (w 4 + w 5 + w 6 + w 7) / 2
  | ⟨5, _⟩ => (w 4 - w 5 + w 6 - w 7) / 2
  | ⟨6, _⟩ => (w 4 + w 5 - w 6 - w 7) / 2
  | ⟨7, _⟩ => (w 4 - w 5 - w 6 + w 7) / 2

theorem qe8_half_block (a b c d p q0 q1 q2 q3 : Int)
    (ha : a = 2 * q0 + p) (hb : b = 2 * q1 + p) (hc : c = 2 * q2 + p) (hd : d = 2 * q3 + p) :
    (a + b + c + d) / 2 = q0 + q1 + q2 + q3 + 2 * p ∧
    (a - b + c - d) / 2 = q0 - q1 + q2 - q3 ∧
    (a + b - c - d) / 2 = q0 + q1 - q2 - q3 ∧
    (a - b - c + d) / 2 = q0 - q1 - q2 + q3 := by
  subst ha hb hc hd
  refine ⟨by omega, by omega, by omega, by omega⟩

theorem qe8_int_8 (x0 x1 x2 x3 x4 x5 x6 x7 : Int)
    (h1 : x1 % 2 = x0 % 2) (h2 : x2 % 2 = x0 % 2) (h3 : x3 % 2 = x0 % 2)
    (h4 : x4 % 2 = x0 % 2) (h5 : x5 % 2 = x0 % 2) (h6 : x6 % 2 = x0 % 2) (h7 : x7 % 2 = x0 % 2)
    (hsum : (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7) % 4 = 0) :
    let y0 := (x0 + x1 + x2 + x3) / 2
    let y1 := (x0 - x1 + x2 - x3) / 2
    let y2 := (x0 + x1 - x2 - x3) / 2
    let y3 := (x0 - x1 - x2 + x3) / 2
    let y4 := (x4 + x5 + x6 + x7) / 2
    let y5 := (x4 - x5 + x6 - x7) / 2
    let y6 := (x4 + x5 - x6 - x7) / 2
    let y7 := (x4 - x5 - x6 + x7) / 2
    (y1 % 2 = y0 % 2 ∧ y2 % 2 = y0 % 2 ∧ y3 % 2 = y0 % 2 ∧
     y4 % 2 = y0 % 2 ∧ y5 % 2 = y0 % 2 ∧ y6 % 2 = y0 % 2 ∧ y7 % 2 = y0 % 2) ∧
    (y0 + y1 + y2 + y3 + y4 + y5 + y6 + y7) % 4 = 0 := by
  let p := x0 % 2
  let q0 := x0 / 2; let q1 := x1 / 2; let q2 := x2 / 2; let q3 := x3 / 2
  let q4 := x4 / 2; let q5 := x5 / 2; let q6 := x6 / 2; let q7 := x7 / 2
  have ex0 : x0 = 2 * q0 + p := by omega
  have ex1 : x1 = 2 * q1 + p := by omega
  have ex2 : x2 = 2 * q2 + p := by omega
  have ex3 : x3 = 2 * q3 + p := by omega
  have ex4 : x4 = 2 * q4 + p := by omega
  have ex5 : x5 = 2 * q5 + p := by omega
  have ex6 : x6 = 2 * q6 + p := by omega
  have ex7 : x7 = 2 * q7 + p := by omega
  have blkA := qe8_half_block x0 x1 x2 x3 p q0 q1 q2 q3 ex0 ex1 ex2 ex3
  have blkB := qe8_half_block x4 x5 x6 x7 p q4 q5 q6 q7 ex4 ex5 ex6 ex7
  have hqsum : (q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7) % 2 = 0 := by
    rw [ex0, ex1, ex2, ex3, ex4, ex5, ex6, ex7] at hsum; omega
  dsimp only []
  rw [blkA.1, blkA.2.1, blkA.2.2.1, blkA.2.2.2, blkB.1, blkB.2.1, blkB.2.2.1, blkB.2.2.2]
  clear blkA blkB ex0 ex1 ex2 ex3 ex4 ex5 ex6 ex7 h1 h2 h3 h4 h5 h6 h7 hsum
  refine ⟨⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩, by omega⟩

theorem QE8Int_preserves_E8 (w : Fin 8 → Int) (hw : In2E8 w) : In2E8 (QE8Int w) := by
  rcases hw with ⟨hp, hsum⟩
  have h := qe8_int_8 (w 0) (w 1) (w 2) (w 3) (w 4) (w 5) (w 6) (w 7)
    (hp 1) (hp 2) (hp 3) (hp 4) (hp 5) (hp 6) (hp 7) hsum
  constructor
  · intro ⟨v, hv⟩
    match v, hv with
    | 0, _ => rfl
    | 1, _ => exact h.1.1
    | 2, _ => exact h.1.2.1
    | 3, _ => exact h.1.2.2.1
    | 4, _ => exact h.1.2.2.2.1
    | 5, _ => exact h.1.2.2.2.2.1
    | 6, _ => exact h.1.2.2.2.2.2.1
    | 7, _ => exact h.1.2.2.2.2.2.2
  · exact h.2

/-- Exact involution (hence bijection) of `QE8Int` on `2*E_8`. -/
theorem QE8Int_involutive (w : Fin 8 → Int) (hw : In2E8 w) :
    ∀ i : Fin 8, QE8Int (QE8Int w) i = w i := by
  rcases hw with ⟨hp, _⟩
  have hb4 : ∀ a b c d : Int, b % 2 = a % 2 → c % 2 = a % 2 → d % 2 = a % 2 →
      let y0 := (a + b + c + d) / 2
      let y1 := (a - b + c - d) / 2
      let y2 := (a + b - c - d) / 2
      let y3 := (a - b - c + d) / 2
      (y0 + y1 + y2 + y3) / 2 = a ∧ (y0 - y1 + y2 - y3) / 2 = b ∧
      (y0 + y1 - y2 - y3) / 2 = c ∧ (y0 - y1 - y2 + y3) / 2 = d := by
    intro a b c d h1 h2 h3; dsimp only []; refine ⟨by omega, by omega, by omega, by omega⟩
  have hA := hb4 (w 0) (w 1) (w 2) (w 3) (hp 1) (hp 2) (hp 3)
  have hB := hb4 (w 4) (w 5) (w 6) (w 7) (by have := hp 4; have := hp 5; omega)
    (by have := hp 4; have := hp 6; omega) (by have := hp 4; have := hp 7; omega)
  intro ⟨v, hv⟩
  match v, hv with
  | 0, _ => exact hA.1
  | 1, _ => exact hA.2.1
  | 2, _ => exact hA.2.2.1
  | 3, _ => exact hA.2.2.2
  | 4, _ => exact hB.1
  | 5, _ => exact hB.2.1
  | 6, _ => exact hB.2.2.1
  | 7, _ => exact hB.2.2.2

/-- Every weight-2 sign flip preserves `2*E_8` (`flipPair a b ∈ W(E_8)`). -/
theorem flipPairInt_preserves_E8 (a b : Fin 8) (hab : a ≠ b) (w : Fin 8 → Int) (hw : In2E8 w) :
    In2E8 (fun i => if i = a ∨ i = b then -w i else w i) := by
  rcases hw with ⟨hp, hsum⟩
  have hneg_mod2 : ∀ x : Int, (-x) % 2 = x % 2 := fun x => by omega
  constructor
  · intro i
    have h0 : (if (0 : Fin 8) = a ∨ (0 : Fin 8) = b then -w 0 else w 0) % 2 = w 0 % 2 := by
      by_cases h : (0 : Fin 8) = a ∨ (0 : Fin 8) = b <;> simp [h] <;> omega
    have hi : (if i = a ∨ i = b then -w i else w i) % 2 = w i % 2 := by
      by_cases h : i = a ∨ i = b <;> simp [h] <;> omega
    rw [hi, h0, hp i]
  · have hsum_diff : ∀ i : Fin 8,
        (if i = a ∨ i = b then -w i else w i) =
        w i - (if i = a then 2 * w a else 0) - (if i = b then 2 * w b else 0) := by
      intro i
      by_cases ha : i = a
      · subst ha; simp [hab]; omega
      · by_cases hb : i = b
        · subst hb; simp [ha]; omega
        · simp [ha, hb]
    have hpa := hp a; have hpb := hp b
    have hsub : (if (0 : Fin 8) = a ∨ 0 = b then -w 0 else w 0) +
        (if (1 : Fin 8) = a ∨ 1 = b then -w 1 else w 1) +
        (if (2 : Fin 8) = a ∨ 2 = b then -w 2 else w 2) +
        (if (3 : Fin 8) = a ∨ 3 = b then -w 3 else w 3) +
        (if (4 : Fin 8) = a ∨ 4 = b then -w 4 else w 4) +
        (if (5 : Fin 8) = a ∨ 5 = b then -w 5 else w 5) +
        (if (6 : Fin 8) = a ∨ 6 = b then -w 6 else w 6) +
        (if (7 : Fin 8) = a ∨ 7 = b then -w 7 else w 7) =
        (w 0 + w 1 + w 2 + w 3 + w 4 + w 5 + w 6 + w 7) - 2 * w a - 2 * w b := by
      rw [hsum_diff 0, hsum_diff 1, hsum_diff 2, hsum_diff 3,
          hsum_diff 4, hsum_diff 5, hsum_diff 6, hsum_diff 7]
      have h1a : (if (0 : Fin 8) = a then 2 * w a else 0) + (if (1 : Fin 8) = a then 2 * w a else 0) +
          (if (2 : Fin 8) = a then 2 * w a else 0) + (if (3 : Fin 8) = a then 2 * w a else 0) +
          (if (4 : Fin 8) = a then 2 * w a else 0) + (if (5 : Fin 8) = a then 2 * w a else 0) +
          (if (6 : Fin 8) = a then 2 * w a else 0) + (if (7 : Fin 8) = a then 2 * w a else 0) = 2 * w a := by
        rcases a with ⟨av, ah⟩
        match av, ah with
        | 0, _ => simp | 1, _ => simp | 2, _ => simp | 3, _ => simp
        | 4, _ => simp | 5, _ => simp | 6, _ => simp | 7, _ => simp
      have h1b : (if (0 : Fin 8) = b then 2 * w b else 0) + (if (1 : Fin 8) = b then 2 * w b else 0) +
          (if (2 : Fin 8) = b then 2 * w b else 0) + (if (3 : Fin 8) = b then 2 * w b else 0) +
          (if (4 : Fin 8) = b then 2 * w b else 0) + (if (5 : Fin 8) = b then 2 * w b else 0) +
          (if (6 : Fin 8) = b then 2 * w b else 0) + (if (7 : Fin 8) = b then 2 * w b else 0) = 2 * w b := by
        rcases b with ⟨bv, bh⟩
        match bv, bh with
        | 0, _ => simp | 1, _ => simp | 2, _ => simp | 3, _ => simp
        | 4, _ => simp | 5, _ => simp | 6, _ => simp | 7, _ => simp
      omega
    rw [hsub]; omega

/-- Every coordinate transposition in `S_8` preserves `2*E_8`. -/
theorem swapInt_preserves_E8 (a b : Fin 8) (w : Fin 8 → Int) (hw : In2E8 w) :
    In2E8 (fun i => w (if i = a then b else if i = b then a else i)) := by
  rcases hw with ⟨hp, hsum⟩
  let f (i : Fin 8) : Int := w (if i = a then b else if i = b then a else i)
  constructor
  · intro i
    have h1 := hp (if i = a then b else if i = b then a else i)
    have h2 := hp (if (0 : Fin 8) = a then b else if (0 : Fin 8) = b then a else 0)
    dsimp only [f]; omega
  · have hstep : ∀ i : Fin 8, f i - w i = (if i = a then w b - w a else 0) + (if i = b then w a - w b else 0) := by
      intro i; dsimp only [f]
      by_cases hab : a = b
      · subst hab; by_cases hi : i = a <;> simp [hi]
      · by_cases ha : i = a
        · subst ha; simp [hab]
        · by_cases hb : i = b
          · subst hb; simp [ha]
          · simp [ha, hb]
    have hsum_a : (if (0 : Fin 8) = a then w b - w a else 0) + (if (1 : Fin 8) = a then w b - w a else 0) +
        (if (2 : Fin 8) = a then w b - w a else 0) + (if (3 : Fin 8) = a then w b - w a else 0) +
        (if (4 : Fin 8) = a then w b - w a else 0) + (if (5 : Fin 8) = a then w b - w a else 0) +
        (if (6 : Fin 8) = a then w b - w a else 0) + (if (7 : Fin 8) = a then w b - w a else 0) = w b - w a := by
      rcases a with ⟨av, ah⟩
      match av, ah with
      | 0, _ => simp | 1, _ => simp | 2, _ => simp | 3, _ => simp
      | 4, _ => simp | 5, _ => simp | 6, _ => simp | 7, _ => simp
    have hsum_b : (if (0 : Fin 8) = b then w a - w b else 0) + (if (1 : Fin 8) = b then w a - w b else 0) +
        (if (2 : Fin 8) = b then w a - w b else 0) + (if (3 : Fin 8) = b then w a - w b else 0) +
        (if (4 : Fin 8) = b then w a - w b else 0) + (if (5 : Fin 8) = b then w a - w b else 0) +
        (if (6 : Fin 8) = b then w a - w b else 0) + (if (7 : Fin 8) = b then w a - w b else 0) = w a - w b := by
      rcases b with ⟨bv, bh⟩
      match bv, bh with
      | 0, _ => simp | 1, _ => simp | 2, _ => simp | 3, _ => simp
      | 4, _ => simp | 5, _ => simp | 6, _ => simp | 7, _ => simp
    have d0 := hstep 0; have d1 := hstep 1; have d2 := hstep 2; have d3 := hstep 3
    have d4 := hstep 4; have d5 := hstep 5; have d6 := hstep 6; have d7 := hstep 7
    have htot : f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 = w 0 + w 1 + w 2 + w 3 + w 4 + w 5 + w 6 + w 7 := by
      omega
    change (f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7) % 4 = 0
    rw [htot]; exact hsum

/-- Explicit Walsh-Hadamard automorphism `H_{16} / 4 ∈ Aut(BW_{16})`. -/
def popParity4 (x : Nat) : Bool :=
  xor (xor ((x &&& 1) == 1) (((x >>> 1) &&& 1) == 1))
      (xor (((x >>> 2) &&& 1) == 1) (((x >>> 3) &&& 1) == 1))

def H16 (u : Fin 16 → K) (i : Fin 16) : K :=
  (finSum (fun j : Fin 16 => (if popParity4 (i.val &&& j.val) then (-1 : K) else 1) * u j)) / 4

private theorem popParity4_xor_and (i j k : Fin 16) :
    xor (popParity4 (i.val &&& j.val)) (popParity4 (i.val &&& k.val)) =
    popParity4 (i.val &&& (j.val ^^^ k.val)) := by
  revert i j k; decide

private def countBool : {d : Nat} → (Fin d → Bool) → Bool → Nat
  | 0, _, _ => 0
  | d + 1, p, b => countBool (fun i : Fin d => p i.castSucc) b + if p ⟨d, Nat.lt_succ_self d⟩ == b then 1 else 0

private theorem finSum_bool_sign {K : Type} [Field K] {d : Nat} (p : Fin d → Bool) :
    finSum (fun i : Fin d => if p i then (-1 : K) else 1) =
    natK (countBool p false) - natK (countBool p true) := by
  induction d with
  | zero => simp [finSum, countBool, natK_zero]; grind
  | succ d ih =>
    simp only [finSum, countBool, ih]
    cases p ⟨d, Nat.lt_succ_self d⟩ <;> simp [natK_succ] <;> grind

private theorem finSum_H16_col {K : Type} [Field K] (m : Fin 16) :
    finSum (fun i : Fin 16 => if popParity4 (i.val &&& m.val) then (-1 : K) else 1) =
    if m = 0 then 16 else 0 := by
  rw [finSum_bool_sign]
  have hF : countBool (fun i : Fin 16 => popParity4 (i.val &&& m.val)) false = if m = 0 then 16 else 8 := by
    revert m; decide
  have hT : countBool (fun i : Fin 16 => popParity4 (i.val &&& m.val)) true = if m = 0 then 0 else 8 := by
    revert m; decide
  rw [hF, hT]
  by_cases hm : m = 0
  · have h16 : natK (K := K) 16 = 16 := (Semiring.ofNat_eq_natCast 16).symm
    simp [hm, natK_zero, h16]; grind
  · simp [hm]; grind

private theorem finSum_H16_gram {K : Type} [Field K] (j k : Fin 16) :
    finSum (fun i : Fin 16 =>
      (if popParity4 (i.val &&& j.val) then (-1 : K) else 1) *
      (if popParity4 (i.val &&& k.val) then (-1 : K) else 1)) =
    if j = k then 16 else 0 := by
  have h1 : ∀ i : Fin 16,
      (if popParity4 (i.val &&& j.val) then (-1 : K) else 1) *
      (if popParity4 (i.val &&& k.val) then (-1 : K) else 1) =
      if popParity4 (i.val &&& (j.val ^^^ k.val)) then (-1 : K) else 1 := by
    intro i; rw [← popParity4_xor_and i j k]
    cases popParity4 (i.val &&& j.val) <;> cases popParity4 (i.val &&& k.val) <;> simp <;> grind
  have hlt : (j.val ^^^ k.val) < 16 := by
    have : ∀ a b : Fin 16, (a.val ^^^ b.val) < 16 := by decide
    exact this j k
  let m : Fin 16 := ⟨j.val ^^^ k.val, hlt⟩
  have hm0 : (m = 0) ↔ (j = k) := by
    have : ∀ a b : Fin 16, ((a.val ^^^ b.val) == 0) = (a == b) := by decide
    have h := this j k
    constructor
    · intro hm
      have hv : j.val ^^^ k.val = 0 := congrArg Fin.val hm
      have hbeq : (j == k) = true := by rw [← h]; simp [hv]
      exact eq_of_beq hbeq
    · intro hjk; subst hjk
      have hbeq : ((j.val ^^^ j.val) == 0) = true := by rw [h]; simp
      exact Fin.ext (eq_of_beq hbeq)
  rw [finSum_congr h1, finSum_H16_col (K := K) m]
  by_cases hjk : j = k
  · simp [hm0.mpr hjk, hjk]
  · have hm : m ≠ 0 := fun h => hjk (hm0.mp h)
    simp [hm, hjk]

/-- Exact orthogonality of `H16`: `‖H16 u‖² = ‖u‖²` for every vector `u : Fin 16 → K`. -/
theorem H16_orth (u : Fin 16 → K) : normSq (H16 u) = normSq u := by
  have h4i : (4 : K)⁻¹ * 4 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 4 (by omega))
  have h16i : (16 : K)⁻¹ * 16 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 16 (by omega))
  unfold normSq H16
  let s (i j : Fin 16) : K := if popParity4 (i.val &&& j.val) then (-1 : K) else 1
  have hsq : ∀ i : Fin 16,
      (finSum (fun j : Fin 16 => s i j * u j) / 4) ^ 2 =
      (16 : K)⁻¹ * finSum (fun j : Fin 16 => finSum (fun k : Fin 16 => s i j * s i k * u j * u k)) := by
    intro i
    have hmul : (finSum (fun j : Fin 16 => s i j * u j)) ^ 2 =
        finSum (fun j : Fin 16 => finSum (fun k : Fin 16 => s i j * s i k * u j * u k)) := by
      have hsq2 : (finSum (fun j : Fin 16 => s i j * u j)) ^ 2 =
          finSum (fun j : Fin 16 => s i j * u j) * finSum (fun k : Fin 16 => s i k * u k) := by grind
      rw [hsq2, ← finSum_mul_const]
      apply finSum_congr; intro j
      rw [← finSum_const_mul]
      apply finSum_congr; intro k; grind
    rw [← hmul]; grind
  change finSum (fun i : Fin 16 => (finSum (fun j : Fin 16 => s i j * u j) / 4) ^ 2) =
         finSum (fun j : Fin 16 => (u j) ^ 2)
  rw [finSum_congr hsq, finSum_const_mul, finSum_swap]
  have hmid : ∀ j : Fin 16,
      finSum (fun i : Fin 16 => finSum (fun k : Fin 16 => s i j * s i k * u j * u k)) =
      16 * (u j) ^ 2 := by
    intro j; rw [finSum_swap]
    have hinner : ∀ k : Fin 16,
        finSum (fun i : Fin 16 => s i j * s i k * u j * u k) =
        if k = j then 16 * (u j) ^ 2 else 0 := by
      intro k
      have hf : (fun i : Fin 16 => s i j * s i k * u j * u k) =
                (fun i : Fin 16 => (s i j * s i k) * (u j * u k)) := by funext i; grind
      rw [hf, finSum_mul_const, finSum_H16_gram j k]
      by_cases hkj : k = j
      · subst hkj; simp; grind
      · have hjk : j ≠ k := fun h => hkj h.symm; simp [hkj, hjk]; grind
    rw [finSum_congr hinner, finSum_ite_eq j (fun _ => 16 * (u j) ^ 2)]
  rw [finSum_congr hmid, finSum_const_mul]; grind

/-- Exact Reed-Muller `RM(1, 4)` codeword evaluator (`32` affine linear Boolean functions on `F_2^4`). -/
def rm1Eval (b0 a0 a1 a2 a3 : Bool) (i : Fin 16) : Int :=
  if xor b0 (xor (a0 && ((i.val &&& 1) == 1))
      (xor (a1 && (((i.val >>> 1) &&& 1) == 1))
        (xor (a2 && (((i.val >>> 2) &&& 1) == 1))
             (a3 && (((i.val >>> 3) &&& 1) == 1))))) then 1 else 0

/-- Exact membership predicate for `sqrt(2) * BW_16 ⊂ Z^16`:
    `w mod 2 ∈ RM(1, 4)` and `∑ w_i ≡ 0 (mod 4)` (covolume `2^12`, `4320` minimal vectors of norm `8`). -/
def InSqrt2BW16 (w : Fin 16 → Int) : Prop :=
  (∃ b0 a0 a1 a2 a3 : Bool, ∀ i : Fin 16, w i % 2 = rm1Eval b0 a0 a1 a2 a3 i) ∧
  (finSum w) % 4 = 0

/-- Exact integer action of `H_{16} / 4` on `sqrt(2) * BW_16`. -/
def h16SignInt (i j : Fin 16) : Int :=
  if popParity4 (i.val &&& j.val) then -1 else 1

def H16Int (w : Fin 16 → Int) (i : Fin 16) : Int :=
  (finSum (fun j : Fin 16 => h16SignInt i j * w j)) / 4

private theorem finSum_int_add {d : Nat} (f g : Fin d → Int) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction d with
  | zero => rfl
  | succ d ih => simp only [finSum, ih]; omega

private theorem finSum_int_sub {d : Nat} (f g : Fin d → Int) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  induction d with
  | zero => rfl
  | succ d ih => simp only [finSum, ih]; omega

private theorem finSum_int_const_mul {d : Nat} (c : Int) (f : Fin d → Int) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction d with
  | zero => simp [finSum]
  | succ d ih => simp only [finSum, ih, Int.mul_add]

private theorem finSum_int_congr {d : Nat} {f g : Fin d → Int} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction d with
  | zero => rfl
  | succ d ih => simp only [finSum, ih (fun i => h i.castSucc), h ⟨d, Nat.lt_succ_self d⟩]

private theorem finSum_int_zero {d : Nat} : finSum (fun _ : Fin d => (0 : Int)) = 0 := by
  induction d with
  | zero => rfl
  | succ k ih => simp only [finSum, ih]; omega

private theorem finSum_int_swap {m n : Nat} (f : Fin m → Fin n → Int) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero => exact finSum_int_zero.symm
  | succ k ih =>
    simp only [finSum, ih, ← finSum_int_add]

private theorem finSum_int_mod2_congr {d : Nat} {f g : Fin d → Int} (h : ∀ i, f i % 2 = g i % 2) :
    (finSum f) % 2 = (finSum g) % 2 := by
  induction d with
  | zero => rfl
  | succ d ih =>
    simp only [finSum]
    have h1 := ih (fun i => h i.castSucc)
    have h2 := h ⟨d, Nat.lt_succ_self d⟩
    omega

private theorem rm1_sum_mod4 (b0 a0 a1 a2 a3 : Bool) :
    (finSum (rm1Eval b0 a0 a1 a2 a3)) % 4 = 0 := by
  revert b0 a0 a1 a2 a3; decide

private theorem rm1_h16_mod8 (b0 a0 a1 a2 a3 : Bool) (i : Fin 16) :
    (finSum (fun j : Fin 16 => h16SignInt i j * rm1Eval b0 a0 a1 a2 a3 j)) % 8 = 0 := by
  revert b0 a0 a1 a2 a3 i; decide

private theorem h16SignInt_col_sum (j : Fin 16) :
    finSum (fun i : Fin 16 => h16SignInt i j) = if j = 0 then 16 else 0 := by
  revert j; decide

private theorem finSum_int_mul_const {d : Nat} (f : Fin d → Int) (c : Int) :
    finSum (fun i => f i * c) = finSum f * c := by
  induction d with
  | zero => simp [finSum]
  | succ d ih => simp only [finSum, ih, Int.add_mul]

private theorem finSum_int_ite_eq {d : Nat} (j : Fin d) (f : Fin d → Int) :
    finSum (fun i : Fin d => if i = j then f i else 0) = f j := by
  induction d with
  | zero => exact j.elim0
  | succ d ih =>
    simp only [finSum]
    by_cases hj : j.val < d
    · have hj_ne : (⟨d, Nat.lt_succ_self d⟩ : Fin (d + 1)) ≠ j := by
        intro h; have hv := congrArg Fin.val h; simp at hv; omega
      let j' : Fin d := ⟨j.val, hj⟩
      have hcast : ∀ i : Fin d, (i.castSucc = j) ↔ (i = j') := by
        intro i; constructor
        · intro h; exact Fin.ext (by have hv := congrArg Fin.val h; simpa [j'] using hv)
        · intro h; exact Fin.ext (by have hv := congrArg Fin.val h; simpa [j'] using hv)
      have hfun : (fun i : Fin d => if i.castSucc = j then f i.castSucc else 0) =
                  (fun i : Fin d => if i = j' then f i.castSucc else 0) := by
        funext i; by_cases hi : i = j'
        · have hic : i.castSucc = j := (hcast i).mpr hi
          simp only [hic, ↓reduceIte]; simp only [hi, ↓reduceIte]
        · have hic : i.castSucc ≠ j := fun h => hi ((hcast i).mp h)
          simp only [hic, ↓reduceIte]; simp only [hi, ↓reduceIte]
      rw [hfun, ih j' (fun i => f i.castSucc)]
      have hj_eq : j'.castSucc = j := Fin.ext rfl
      simp [hj_ne, hj_eq]
    · have hj_eq : j = ⟨d, Nat.lt_succ_self d⟩ := Fin.ext (by have := j.isLt; simp; omega)
      subst hj_eq
      have hz : ∀ i : Fin d, (if i.castSucc = ⟨d, Nat.lt_succ_self d⟩ then f i.castSucc else 0) = 0 := by
        intro i
        have hne : i.castSucc ≠ ⟨d, Nat.lt_succ_self d⟩ := by
          intro h; have hv := congrArg Fin.val h; simp at hv; omega
        simp [hne]
      rw [finSum_int_congr hz, finSum_int_zero]; simp

private theorem finSum_int_ite0 (f : Fin 16 → Int) :
    finSum (fun j : Fin 16 => (if j = 0 then (16 : Int) else 0) * f j) = 16 * f 0 := by
  have h1 : ∀ j : Fin 16, (if j = 0 then (16 : Int) else 0) * f j = if j = 0 then 16 * f j else 0 := by
    intro j; by_cases hj : j = 0 <;> simp [hj]
  rw [finSum_int_congr h1, finSum_int_ite_eq 0 (fun j => 16 * f j)]

private theorem popParity4_mod2_decomp (i j : Fin 16) :
    ((if popParity4 (i.val &&& j.val) then (1 : Int) else 0)) % 2 =
    ((if (i.val &&& 1) == 1 then (if (j.val &&& 1) == 1 then (1 : Int) else 0) else 0) +
     (if ((i.val >>> 1) &&& 1) == 1 then (if ((j.val >>> 1) &&& 1) == 1 then (1 : Int) else 0) else 0) +
     (if ((i.val >>> 2) &&& 1) == 1 then (if ((j.val >>> 2) &&& 1) == 1 then (1 : Int) else 0) else 0) +
     (if ((i.val >>> 3) &&& 1) == 1 then (if ((j.val >>> 3) &&& 1) == 1 then (1 : Int) else 0) else 0)) % 2 := by
  revert i j; decide

private theorem mul_bool_int (b c : Bool) (x : Int) :
    (if b then (1 : Int) else 0) * ((if c then (1 : Int) else 0) * x) =
    (if b then (if c then (1 : Int) else 0) else 0) * x := by
  cases b <;> cases c <;> simp

private theorem int_mod2_self_bool (x : Int) :
    x % 2 = if (x % 2 == 1) then 1 else 0 := by
  cases h : (x % 2 == 1) <;> simp_all <;> omega

private theorem int_mod2_add_xor (a b : Bool) (x y : Int)
    (hx : x % 2 = if a then 1 else 0) (hy : y % 2 = if b then 1 else 0) :
    (x + y) % 2 = if xor a b then 1 else 0 := by
  cases a <;> cases b <;> simp at hx hy ⊢ <;> omega

private theorem int_mod2_bool_mul (b a : Bool) (x : Int)
    (hx : x % 2 = if a then 1 else 0) :
    ((if b then (1 : Int) else 0) * x) % 2 = if (a && b) then 1 else 0 := by
  cases b <;> cases a <;> simp at hx ⊢ <;> omega

/-- Exact lattice automorphism theorem for `BW_{16}`: `H_{16}/4` preserves `sqrt(2) * BW_{16}`! -/
theorem H16Int_preserves_BW16 (w : Fin 16 → Int) (hw : InSqrt2BW16 w) :
    InSqrt2BW16 (H16Int w) := by
  rcases hw with ⟨⟨b0, a0, a1, a2, a3, hrm⟩, hsum4⟩
  let c : Fin 16 → Int := rm1Eval b0 a0 a1 a2 a3
  let q : Fin 16 → Int := fun j => w j / 2
  have hw_decomp : ∀ j : Fin 16, w j = 2 * q j + c j := by
    intro j; have := hrm j; dsimp only [q, c]; omega
  have hsum_w : finSum w = 2 * finSum q + finSum c := by
    have h1 : finSum w = finSum (fun j => 2 * q j + c j) := finSum_int_congr hw_decomp
    rw [h1, finSum_int_add, finSum_int_const_mul]
  have hq_even : (finSum q) % 2 = 0 := by
    have hc4 := rm1_sum_mod4 b0 a0 a1 a2 a3
    change (finSum c) % 4 = 0 at hc4
    omega
  let S : Int := finSum q / 2
  have hSq : finSum q = 2 * S := by dsimp only [S]; omega
  let p (i j : Fin 16) : Int := if popParity4 (i.val &&& j.val) then 1 else 0
  have hraw : ∀ i : Fin 16,
      finSum (fun j => h16SignInt i j * w j) =
      finSum (fun j => h16SignInt i j * c j) +
      4 * (S - finSum (fun j => p i j * q j)) := by
    intro i
    have hsplit : finSum (fun j => h16SignInt i j * w j) =
        finSum (fun j => h16SignInt i j * c j) + 2 * finSum (fun j => h16SignInt i j * q j) := by
      have h1 : ∀ j, h16SignInt i j * w j = h16SignInt i j * c j + 2 * (h16SignInt i j * q j) := by
        intro j; rw [hw_decomp j]; dsimp only [h16SignInt]; cases popParity4 (i.val &&& j.val) <;> simp <;> omega
      rw [finSum_int_congr h1, finSum_int_add, finSum_int_const_mul]
    have hqsign : finSum (fun j => h16SignInt i j * q j) =
        finSum q - 2 * finSum (fun j => p i j * q j) := by
      have h1 : ∀ j, h16SignInt i j * q j = q j - 2 * (p i j * q j) := by
        intro j; dsimp only [h16SignInt, p]; cases popParity4 (i.val &&& j.val) <;> simp <;> omega
      rw [finSum_int_congr h1, finSum_int_sub, finSum_int_const_mul]
    rw [hsplit, hqsign, hSq]; omega
  have hdiv4 : ∀ i : Fin 16,
      H16Int w i =
      (finSum (fun j => h16SignInt i j * c j)) / 4 + (S - finSum (fun j => p i j * q j)) := by
    intro i
    unfold H16Int
    rw [hraw i]
    have hc8 := rm1_h16_mod8 b0 a0 a1 a2 a3 i
    change (finSum (fun j => h16SignInt i j * c j)) % 8 = 0 at hc8
    omega
  have h4mul : ∀ i : Fin 16, 4 * H16Int w i = finSum (fun j => h16SignInt i j * w j) := by
    intro i
    rw [hdiv4 i, hraw i]
    have hc8 := rm1_h16_mod8 b0 a0 a1 a2 a3 i
    change (finSum (fun j => h16SignInt i j * c j)) % 8 = 0 at hc8
    omega
  constructor
  · let T0 : Int := finSum (fun j : Fin 16 => (if (j.val &&& 1) == 1 then (1 : Int) else 0) * q j)
    let T1 : Int := finSum (fun j : Fin 16 => (if ((j.val >>> 1) &&& 1) == 1 then (1 : Int) else 0) * q j)
    let T2 : Int := finSum (fun j : Fin 16 => (if ((j.val >>> 2) &&& 1) == 1 then (1 : Int) else 0) * q j)
    let T3 : Int := finSum (fun j : Fin 16 => (if ((j.val >>> 3) &&& 1) == 1 then (1 : Int) else 0) * q j)
    refine ⟨(S % 2 == 1), (T0 % 2 == 1), (T1 % 2 == 1), (T2 % 2 == 1), (T3 % 2 == 1), ?_⟩
    intro i
    have hc8 := rm1_h16_mod8 b0 a0 a1 a2 a3 i
    change (finSum (fun j => h16SignInt i j * c j)) % 8 = 0 at hc8
    have hstep1 : H16Int w i % 2 = (S + finSum (fun j => p i j * q j)) % 2 := by
      rw [hdiv4 i]; omega
    let bi0 : Int := if (i.val &&& 1) == 1 then 1 else 0
    let bi1 : Int := if ((i.val >>> 1) &&& 1) == 1 then 1 else 0
    let bi2 : Int := if ((i.val >>> 2) &&& 1) == 1 then 1 else 0
    let bi3 : Int := if ((i.val >>> 3) &&& 1) == 1 then 1 else 0
    have hmod_p : (finSum (fun j => p i j * q j)) % 2 =
        (bi0 * T0 + bi1 * T1 + bi2 * T2 + bi3 * T3) % 2 := by
      have hterm : ∀ j : Fin 16,
          (p i j * q j) % 2 =
          (bi0 * ((if (j.val &&& 1) == 1 then (1 : Int) else 0) * q j) +
           bi1 * ((if ((j.val >>> 1) &&& 1) == 1 then (1 : Int) else 0) * q j) +
           bi2 * ((if ((j.val >>> 2) &&& 1) == 1 then (1 : Int) else 0) * q j) +
           bi3 * ((if ((j.val >>> 3) &&& 1) == 1 then (1 : Int) else 0) * q j)) % 2 := by
        intro j
        have hp2 := popParity4_mod2_decomp i j
        change (p i j) % 2 = _ at hp2
        have hmul_mod : ∀ a b : Int, (a * b) % 2 = ((a % 2) * b) % 2 := by
          intro a b; rw [Int.mul_emod, Int.mul_emod (a % 2) b, Int.emod_emod]
        rw [hmul_mod (p i j) (q j), hp2, ← hmul_mod]
        dsimp only [bi0, bi1, bi2, bi3]
        rw [mul_bool_int, mul_bool_int, mul_bool_int, mul_bool_int]
        rw [Int.add_mul, Int.add_mul, Int.add_mul]
      rw [finSum_int_mod2_congr hterm, finSum_int_add, finSum_int_add, finSum_int_add,
          finSum_int_const_mul, finSum_int_const_mul, finSum_int_const_mul, finSum_int_const_mul]
    rw [hstep1]
    have hcomb : (S + finSum (fun j => p i j * q j)) % 2 =
        (S + (bi0 * T0 + (bi1 * T1 + (bi2 * T2 + bi3 * T3)))) % 2 := by omega
    rw [hcomb]
    unfold rm1Eval
    have mS := int_mod2_self_bool S
    have m0 := int_mod2_bool_mul ((i.val &&& 1) == 1) (T0 % 2 == 1) T0 (int_mod2_self_bool T0)
    have m1 := int_mod2_bool_mul (((i.val >>> 1) &&& 1) == 1) (T1 % 2 == 1) T1 (int_mod2_self_bool T1)
    have m2 := int_mod2_bool_mul (((i.val >>> 2) &&& 1) == 1) (T2 % 2 == 1) T2 (int_mod2_self_bool T2)
    have m3 := int_mod2_bool_mul (((i.val >>> 3) &&& 1) == 1) (T3 % 2 == 1) T3 (int_mod2_self_bool T3)
    have m23 := int_mod2_add_xor _ _ _ _ m2 m3
    have m123 := int_mod2_add_xor _ _ _ _ m1 m23
    have m0123 := int_mod2_add_xor _ _ _ _ m0 m123
    exact int_mod2_add_xor _ _ _ _ mS m0123
  · have htot : 4 * finSum (H16Int w) = 16 * w 0 := by
      rw [← finSum_int_const_mul, finSum_int_congr h4mul, finSum_int_swap]
      have hcol : ∀ j : Fin 16,
          finSum (fun i : Fin 16 => h16SignInt i j * w j) =
          (if j = 0 then (16 : Int) else 0) * w j := by
        intro j; rw [finSum_int_mul_const, h16SignInt_col_sum j]
      rw [finSum_int_congr hcol, finSum_int_ite0]
    omega

/-- Exact divisibility `4 * H16Int w i = ∑_j h16SignInt i j * w j` for all `w ∈ sqrt(2)*BW_16`. -/
theorem H16Int_mul4 (w : Fin 16 → Int) (hw : InSqrt2BW16 w) (i : Fin 16) :
    4 * H16Int w i = finSum (fun j : Fin 16 => h16SignInt i j * w j) := by
  rcases hw with ⟨⟨b0, a0, a1, a2, a3, hrm⟩, hsum4⟩
  let c : Fin 16 → Int := rm1Eval b0 a0 a1 a2 a3
  let q : Fin 16 → Int := fun j => w j / 2
  have hw_decomp : ∀ j : Fin 16, w j = 2 * q j + c j := by
    intro j; have := hrm j; dsimp only [q, c]; omega
  have hsum_w : finSum w = 2 * finSum q + finSum c := by
    rw [finSum_int_congr hw_decomp, finSum_int_add, finSum_int_const_mul]
  have hq_even : (finSum q) % 2 = 0 := by
    have hc4 := rm1_sum_mod4 b0 a0 a1 a2 a3
    change (finSum c) % 4 = 0 at hc4; omega
  let S : Int := finSum q / 2
  have hSq : finSum q = 2 * S := by dsimp only [S]; omega
  let p (i j : Fin 16) : Int := if popParity4 (i.val &&& j.val) then 1 else 0
  have hsplit : finSum (fun j => h16SignInt i j * w j) =
      finSum (fun j => h16SignInt i j * c j) + 2 * finSum (fun j => h16SignInt i j * q j) := by
    have h1 : ∀ j, h16SignInt i j * w j = h16SignInt i j * c j + 2 * (h16SignInt i j * q j) := by
      intro j; rw [hw_decomp j]; dsimp only [h16SignInt]; cases popParity4 (i.val &&& j.val) <;> simp <;> omega
    rw [finSum_int_congr h1, finSum_int_add, finSum_int_const_mul]
  have hqsign : finSum (fun j => h16SignInt i j * q j) =
      finSum q - 2 * finSum (fun j => p i j * q j) := by
    have h1 : ∀ j, h16SignInt i j * q j = q j - 2 * (p i j * q j) := by
      intro j; dsimp only [h16SignInt, p]; cases popParity4 (i.val &&& j.val) <;> simp <;> omega
    rw [finSum_int_congr h1, finSum_int_sub, finSum_int_const_mul]
  have hc8 := rm1_h16_mod8 b0 a0 a1 a2 a3 i
  change (finSum (fun j => h16SignInt i j * c j)) % 8 = 0 at hc8
  unfold H16Int; rw [hsplit, hqsign, hSq]; omega

private theorem h16SignInt_gram (k j : Fin 16) :
    finSum (fun i : Fin 16 => h16SignInt k i * h16SignInt i j) = if j = k then 16 else 0 := by
  revert k j; decide

/-- Exact involution (hence bijection) of `H16Int` on `sqrt(2) * BW_16`. -/
theorem H16Int_involutive (w : Fin 16 → Int) (hw : InSqrt2BW16 w) (k : Fin 16) :
    H16Int (H16Int w) k = w k := by
  have hw' : InSqrt2BW16 (H16Int w) := H16Int_preserves_BW16 w hw
  have h1 : 4 * H16Int (H16Int w) k = finSum (fun i : Fin 16 => h16SignInt k i * H16Int w i) :=
    H16Int_mul4 (H16Int w) hw' k
  have h2 : 16 * H16Int (H16Int w) k =
      finSum (fun i : Fin 16 => h16SignInt k i * (4 * H16Int w i)) := by
    have ha : 16 * H16Int (H16Int w) k = 4 * (4 * H16Int (H16Int w) k) := by omega
    rw [ha, h1, ← finSum_int_const_mul]
    apply finSum_int_congr; intro i; dsimp only [h16SignInt]
    cases popParity4 (k.val &&& i.val) <;> simp <;> omega
  have h3 : finSum (fun i : Fin 16 => h16SignInt k i * (4 * H16Int w i)) = 16 * w k := by
    have hsub : ∀ i : Fin 16,
        h16SignInt k i * (4 * H16Int w i) =
        finSum (fun j : Fin 16 => (h16SignInt k i * h16SignInt i j) * w j) := by
      intro i; rw [H16Int_mul4 w hw i, ← finSum_int_const_mul]
      apply finSum_int_congr; intro j; exact (Int.mul_assoc _ _ _).symm
    rw [finSum_int_congr hsub, finSum_int_swap]
    have hinner : ∀ j : Fin 16,
        finSum (fun i : Fin 16 => (h16SignInt k i * h16SignInt i j) * w j) =
        if j = k then 16 * w j else 0 := by
      intro j; rw [finSum_int_mul_const, h16SignInt_gram k j]
      by_cases hjk : j = k <;> simp [hjk]
    rw [finSum_int_congr hinner, finSum_int_ite_eq k (fun j => 16 * w j)]
  omega

/-- Dual Reed-Muller code `RM(2, 4) = RM(1, 4)⊥`: sign masks orthogonal mod 2 to all 32 `RM(1,4)` words. -/
def InRM2 (s : Fin 16 → Bool) : Prop :=
  ∀ b0 a0 a1 a2 a3 : Bool,
    (finSum (fun i : Fin 16 => (if s i then (1 : Int) else 0) * rm1Eval b0 a0 a1 a2 a3 i)) % 2 = 0

/-- Every sign flip with mask `s ∈ RM(2, 4)` preserves `sqrt(2) * BW_16`! -/
theorem rm2_sign_flips_preserve_BW16 (s : Fin 16 → Bool) (hs : InRM2 s)
    (w : Fin 16 → Int) (hw : InSqrt2BW16 w) :
    InSqrt2BW16 (fun i => if s i then -w i else w i) := by
  rcases hw with ⟨⟨b0, a0, a1, a2, a3, hrm⟩, hsum4⟩
  constructor
  · refine ⟨b0, a0, a1, a2, a3, fun i => ?_⟩
    have hi := hrm i
    cases s i <;> simp <;> omega
  · have hdiff : ∀ i : Fin 16,
        (if s i then -w i else w i) = w i - 2 * ((if s i then (1 : Int) else 0) * w i) := by
      intro i; cases s i <;> simp <;> omega
    rw [finSum_int_congr hdiff, finSum_int_sub, finSum_int_const_mul]
    have hmod2 : ∀ i : Fin 16,
        ((if s i then (1 : Int) else 0) * w i) % 2 =
        ((if s i then (1 : Int) else 0) * rm1Eval b0 a0 a1 a2 a3 i) % 2 := by
      intro i; have hi := hrm i
      cases s i <;> simp <;> omega
    have hdot := finSum_int_mod2_congr hmod2
    have hrm2 := hs b0 a0 a1 a2 a3
    omega

/-- Explicit weight-4 affine 2-flat in `F_2^4`: `{a, a⊕u, a⊕v, a⊕u⊕v}` (`u ≠ 0, v ≠ 0, u ≠ v`). -/
def twoFlatRM2 (a u v : Fin 16) (i : Fin 16) : Bool :=
  (i.val == a.val) || (i.val == (a.val ^^^ u.val)) ||
  (i.val == (a.val ^^^ v.val)) || (i.val == (a.val ^^^ u.val ^^^ v.val))

private theorem rm1Eval_eq_pop (b0 a0 a1 a2 a3 : Bool) (x : Fin 16) :
    rm1Eval b0 a0 a1 a2 a3 x =
    if xor b0 (popParity4
      (((if a0 then 1 else 0) + (if a1 then 2 else 0) + (if a2 then 4 else 0) + (if a3 then 8 else 0)) &&& x.val))
    then 1 else 0 := by
  revert b0 a0 a1 a2 a3 x; decide

private theorem nat_xor_cancel_left (a b c : Nat) (h : a ^^^ b = a ^^^ c) : b = c := by
  have h1 : a ^^^ (a ^^^ b) = a ^^^ (a ^^^ c) := congrArg (a ^^^ ·) h
  rw [← Nat.xor_assoc, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor, Nat.zero_xor] at h1
  exact h1

private theorem nat_xor_lt16 {x y : Nat} (hx : x < 16) (hy : y < 16) : (x ^^^ y) < 16 := by
  have h : ∀ p q : Fin 16, (p.val ^^^ q.val) < 16 := by decide
  exact h ⟨x, hx⟩ ⟨y, hy⟩

private theorem twoFlatRM2_orth (a u v : Fin 16) (b0 a0 a1 a2 a3 : Bool) :
    u ≠ 0 → v ≠ 0 → u ≠ v →
    (finSum (fun i : Fin 16 => (if twoFlatRM2 a u v i then (1 : Int) else 0) * rm1Eval b0 a0 a1 a2 a3 i)) % 2 = 0 := by
  intro hu hv huv
  have hu_v : u.val ≠ 0 := fun h => hu (Fin.ext h)
  have hv_v : v.val ≠ 0 := fun h => hv (Fin.ext h)
  have huv_v : u.val ≠ v.val := fun h => huv (Fin.ext h)
  have h12 : a.val ≠ (a.val ^^^ u.val) := fun h =>
    hu_v (nat_xor_cancel_left a.val 0 u.val (by rw [Nat.xor_zero]; exact h)).symm
  have h13 : a.val ≠ (a.val ^^^ v.val) := fun h =>
    hv_v (nat_xor_cancel_left a.val 0 v.val (by rw [Nat.xor_zero]; exact h)).symm
  have h14 : a.val ≠ (a.val ^^^ u.val ^^^ v.val) := by
    intro h
    have h0 : u.val ^^^ v.val = 0 :=
      (nat_xor_cancel_left a.val 0 (u.val ^^^ v.val) (by rw [Nat.xor_zero, ← Nat.xor_assoc]; exact h)).symm
    have h2 : u.val = v.val :=
      nat_xor_cancel_left u.val u.val v.val (by rw [Nat.xor_self]; exact h0.symm)
    exact huv_v h2
  have h23 : (a.val ^^^ u.val) ≠ (a.val ^^^ v.val) := fun h => huv_v (nat_xor_cancel_left a.val u.val v.val h)
  have h24 : (a.val ^^^ u.val) ≠ (a.val ^^^ u.val ^^^ v.val) := fun h =>
    hv_v (nat_xor_cancel_left (a.val ^^^ u.val) 0 v.val (by rw [Nat.xor_zero]; exact h)).symm
  have h34 : (a.val ^^^ v.val) ≠ (a.val ^^^ u.val ^^^ v.val) := by
    intro h
    have h' : (a.val ^^^ v.val) ^^^ 0 = (a.val ^^^ v.val) ^^^ u.val := by
      rw [Nat.xor_zero, Nat.xor_assoc, Nat.xor_comm v.val u.val, ← Nat.xor_assoc]; exact h
    exact hu_v (nat_xor_cancel_left (a.val ^^^ v.val) 0 u.val h').symm
  have hlt_u : (a.val ^^^ u.val) < 16 := nat_xor_lt16 a.isLt u.isLt
  have hlt_v : (a.val ^^^ v.val) < 16 := nat_xor_lt16 a.isLt v.isLt
  have hlt_uv : (a.val ^^^ u.val ^^^ v.val) < 16 := nat_xor_lt16 hlt_u v.isLt
  let p1 : Fin 16 := a
  let p2 : Fin 16 := ⟨a.val ^^^ u.val, hlt_u⟩
  let p3 : Fin 16 := ⟨a.val ^^^ v.val, hlt_v⟩
  let p4 : Fin 16 := ⟨a.val ^^^ u.val ^^^ v.val, hlt_uv⟩
  have hp12 : p1 ≠ p2 := fun h => h12 (congrArg Fin.val h)
  have hp13 : p1 ≠ p3 := fun h => h13 (congrArg Fin.val h)
  have hp14 : p1 ≠ p4 := fun h => h14 (congrArg Fin.val h)
  have hp23 : p2 ≠ p3 := fun h => h23 (congrArg Fin.val h)
  have hp24 : p2 ≠ p4 := fun h => h24 (congrArg Fin.val h)
  have hp34 : p3 ≠ p4 := fun h => h34 (congrArg Fin.val h)
  have hterm : ∀ x : Fin 16,
      (if twoFlatRM2 a u v x then (1 : Int) else 0) * rm1Eval b0 a0 a1 a2 a3 x =
      (if x = p1 then rm1Eval b0 a0 a1 a2 a3 x else 0) +
      (if x = p2 then rm1Eval b0 a0 a1 a2 a3 x else 0) +
      (if x = p3 then rm1Eval b0 a0 a1 a2 a3 x else 0) +
      (if x = p4 then rm1Eval b0 a0 a1 a2 a3 x else 0) := by
    intro x
    have c1 : (x.val == a.val) = decide (x = p1) := by
      by_cases h : x = p1
      · subst h; simp [p1]
      · have hv' : x.val ≠ a.val := fun e => h (Fin.ext e)
        simp [h, hv']
    have c2 : (x.val == (a.val ^^^ u.val)) = decide (x = p2) := by
      by_cases h : x = p2
      · subst h; simp [p2]
      · have hv' : x.val ≠ (a.val ^^^ u.val) := fun e => h (Fin.ext e)
        simp [h, hv']
    have c3 : (x.val == (a.val ^^^ v.val)) = decide (x = p3) := by
      by_cases h : x = p3
      · subst h; simp [p3]
      · have hv' : x.val ≠ (a.val ^^^ v.val) := fun e => h (Fin.ext e)
        simp [h, hv']
    have c4 : (x.val == (a.val ^^^ u.val ^^^ v.val)) = decide (x = p4) := by
      by_cases h : x = p4
      · subst h; simp [p4]
      · have hv' : x.val ≠ (a.val ^^^ u.val ^^^ v.val) := fun e => h (Fin.ext e)
        simp [h, hv']
    unfold twoFlatRM2; rw [c1, c2, c3, c4]
    by_cases e1 : x = p1
    · rw [e1]; simp [hp12, hp13, hp14]
    · by_cases e2 : x = p2
      · rw [e2]; simp [hp12.symm, hp23, hp24]
      · by_cases e3 : x = p3
        · rw [e3]; simp [hp13.symm, hp23.symm, hp34]
        · by_cases e4 : x = p4
          · rw [e4]; simp [hp14.symm, hp24.symm, hp34.symm]
          · simp [e1, e2, e3, e4]
  rw [finSum_int_congr hterm, finSum_int_add, finSum_int_add, finSum_int_add,
      finSum_int_ite_eq p1, finSum_int_ite_eq p2, finSum_int_ite_eq p3, finSum_int_ite_eq p4]
  rw [rm1Eval_eq_pop, rm1Eval_eq_pop, rm1Eval_eq_pop, rm1Eval_eq_pop]
  let m : Fin 16 := ⟨(if a0 then 1 else 0) + (if a1 then 2 else 0) + (if a2 then 4 else 0) + (if a3 then 8 else 0),
    by cases a0 <;> cases a1 <;> cases a2 <;> cases a3 <;> decide⟩
  have hp2_eq : popParity4 (m.val &&& p2.val) = xor (popParity4 (m.val &&& a.val)) (popParity4 (m.val &&& u.val)) :=
    (popParity4_xor_and m a u).symm
  have hp3_eq : popParity4 (m.val &&& p3.val) = xor (popParity4 (m.val &&& a.val)) (popParity4 (m.val &&& v.val)) :=
    (popParity4_xor_and m a v).symm
  have hp4_eq : popParity4 (m.val &&& p4.val) =
      xor (xor (popParity4 (m.val &&& a.val)) (popParity4 (m.val &&& u.val))) (popParity4 (m.val &&& v.val)) := by
    have h1 : popParity4 (m.val &&& p4.val) = xor (popParity4 (m.val &&& p2.val)) (popParity4 (m.val &&& v.val)) :=
      (popParity4_xor_and m p2 v).symm
    rw [h1, hp2_eq]
  change ((if xor b0 (popParity4 (m.val &&& a.val)) then (1 : Int) else 0) +
          (if xor b0 (popParity4 (m.val &&& p2.val)) then 1 else 0) +
          (if xor b0 (popParity4 (m.val &&& p3.val)) then 1 else 0) +
          (if xor b0 (popParity4 (m.val &&& p4.val)) then 1 else 0)) % 2 = 0
  rw [hp2_eq, hp3_eq, hp4_eq]
  cases b0 <;> cases popParity4 (m.val &&& a.val) <;>
  cases popParity4 (m.val &&& u.val) <;> cases popParity4 (m.val &&& v.val) <;> rfl

theorem twoFlatRM2_in_RM2 (a u v : Fin 16) (hu : u ≠ 0) (hv : v ≠ 0) (huv : u ≠ v) :
    InRM2 (twoFlatRM2 a u v) :=
  fun b0 a0 a1 a2 a3 => twoFlatRM2_orth a u v b0 a0 a1 a2 a3 hu hv huv

/-- Combinatorial pigeonhole lemma: for ANY `a` and ANY 5 indices `j1..j5` in `Fin 16`,
    there exists a weight-4 2-flat `twoFlatRM2 a u v ∈ RM(2,4)` hitting `{a, j1..j5}` ONLY at `a`! -/
theorem exists_disjoint_2flat_fin16 (a j1 j2 j3 j4 j5 : Fin 16)
    (h1 : j1 ≠ a) (h2 : j2 ≠ a) (h3 : j3 ≠ a) (h4 : j4 ≠ a) (h5 : j5 ≠ a) :
    ∃ u v : Fin 16, u ≠ 0 ∧ v ≠ 0 ∧ u ≠ v ∧
      twoFlatRM2 a u v a = true ∧
      twoFlatRM2 a u v j1 = false ∧ twoFlatRM2 a u v j2 = false ∧
      twoFlatRM2 a u v j3 = false ∧ twoFlatRM2 a u v j4 = false ∧
      twoFlatRM2 a u v j5 = false := by
  -- Step 1: Pick nonzero u ∈ {1..6} not in {a⊕j1, ..., a⊕j5} (6 choices vs 5 forbidden values!)
  let f1 := a.val ^^^ j1.val; let f2 := a.val ^^^ j2.val; let f3 := a.val ^^^ j3.val
  let f4 := a.val ^^^ j4.val; let f5 := a.val ^^^ j5.val
  have hu_ex : ∃ u : Fin 16, u ≠ 0 ∧ u.val ≠ f1 ∧ u.val ≠ f2 ∧ u.val ≠ f3 ∧ u.val ≠ f4 ∧ u.val ≠ f5 := by
    by_cases c1 : (1 : Nat) ≠ f1 ∧ 1 ≠ f2 ∧ 1 ≠ f3 ∧ 1 ≠ f4 ∧ 1 ≠ f5
    · exact ⟨⟨1, by omega⟩, by decide, c1⟩
    by_cases c2 : (2 : Nat) ≠ f1 ∧ 2 ≠ f2 ∧ 2 ≠ f3 ∧ 2 ≠ f4 ∧ 2 ≠ f5
    · exact ⟨⟨2, by omega⟩, by decide, c2⟩
    by_cases c3 : (3 : Nat) ≠ f1 ∧ 3 ≠ f2 ∧ 3 ≠ f3 ∧ 3 ≠ f4 ∧ 3 ≠ f5
    · exact ⟨⟨3, by omega⟩, by decide, c3⟩
    by_cases c4 : (4 : Nat) ≠ f1 ∧ 4 ≠ f2 ∧ 4 ≠ f3 ∧ 4 ≠ f4 ∧ 4 ≠ f5
    · exact ⟨⟨4, by omega⟩, by decide, c4⟩
    by_cases c5 : (5 : Nat) ≠ f1 ∧ 5 ≠ f2 ∧ 5 ≠ f3 ∧ 5 ≠ f4 ∧ 5 ≠ f5
    · exact ⟨⟨5, by omega⟩, by decide, c5⟩
    by_cases c6 : (6 : Nat) ≠ f1 ∧ 6 ≠ f2 ∧ 6 ≠ f3 ∧ 6 ≠ f4 ∧ 6 ≠ f5
    · exact ⟨⟨6, by omega⟩, by decide, c6⟩
    omega
  rcases hu_ex with ⟨u, hu0, hu1, hu2, hu3, hu4, hu5⟩
  -- Step 2: Pick nonzero v ∈ {1..12} avoiding {u, f1..f5, f1⊕u..f5⊕u} (12 choices vs 11 forbidden!)
  let g1 := f1 ^^^ u.val; let g2 := f2 ^^^ u.val; let g3 := f3 ^^^ u.val
  let g4 := f4 ^^^ u.val; let g5 := f5 ^^^ u.val
  have hv_ex : ∃ v : Fin 16, v ≠ 0 ∧ v ≠ u ∧
      v.val ≠ f1 ∧ v.val ≠ f2 ∧ v.val ≠ f3 ∧ v.val ≠ f4 ∧ v.val ≠ f5 ∧
      v.val ≠ g1 ∧ v.val ≠ g2 ∧ v.val ≠ g3 ∧ v.val ≠ g4 ∧ v.val ≠ g5 := by
    let bad (k : Nat) : Prop :=
      k = u.val ∨ k = f1 ∨ k = f2 ∨ k = f3 ∨ k = f4 ∨ k = f5 ∨
      k = g1 ∨ k = g2 ∨ k = g3 ∨ k = g4 ∨ k = g5
    let badArr : Fin 11 → Nat
      | ⟨0, _⟩ => u.val | ⟨1, _⟩ => f1 | ⟨2, _⟩ => f2 | ⟨3, _⟩ => f3 | ⟨4, _⟩ => f4 | ⟨5, _⟩ => f5
      | ⟨6, _⟩ => g1 | ⟨7, _⟩ => g2 | ⟨8, _⟩ => g3 | ⟨9, _⟩ => g4 | ⟨10, _⟩ => g5
    let ind (x k : Nat) : Int := if x == k then 1 else 0
    have hle : ∀ x : Nat, finSum (fun k : Fin 12 => ind x (k.val + 1)) ≤ 1 := by
      intro x
      by_cases hx : 1 ≤ x ∧ x ≤ 12
      · let k0 : Fin 12 := ⟨x - 1, by omega⟩
        have hcongr : ∀ k : Fin 12, ind x (k.val + 1) = if k = k0 then (1 : Int) else 0 := by
          intro k; dsimp only [ind]
          by_cases hk : k = k0
          · subst hk; have : x = k0.val + 1 := by dsimp only [k0]; omega
            simp [this]
          · have hne : x ≠ k.val + 1 := by
              intro h; apply hk; apply Fin.ext; dsimp only [k0]; omega
            simp [hk, hne]
        rw [finSum_int_congr hcongr, finSum_int_ite_eq k0 (fun _ => (1 : Int))]; omega
      · have hcongr : ∀ k : Fin 12, ind x (k.val + 1) = 0 := by
          intro k; dsimp only [ind]
          have hne : x ≠ k.val + 1 := by have := k.isLt; omega
          simp [hne]
        rw [finSum_int_congr hcongr, finSum_int_zero]; omega
    have hge : ∀ k : Fin 12, bad (k.val + 1) →
        1 ≤ finSum (fun j : Fin 11 => ind (badArr j) (k.val + 1)) := by
      intro k hk
      have hpos : ∀ j : Fin 11, 0 ≤ ind (badArr j) (k.val + 1) := by
        intro j; dsimp only [ind]; cases (badArr j == k.val + 1) <;> simp
      have hfrom : ∀ j : Fin 11, badArr j = k.val + 1 →
          1 ≤ finSum (fun r : Fin 11 => ind (badArr r) (k.val + 1)) := by
        intro j hj
        have h1 : ind (badArr j) (k.val + 1) = 1 := by dsimp only [ind]; rw [hj]; simp
        have hsplit : finSum (fun r : Fin 11 => ind (badArr r) (k.val + 1)) =
            finSum (fun r : Fin 11 => if r = j then ind (badArr r) (k.val + 1) else 0) +
            finSum (fun r : Fin 11 => if r = j then 0 else ind (badArr r) (k.val + 1)) := by
          rw [← finSum_int_add]; apply finSum_int_congr; intro r; by_cases hr : r = j <;> simp [hr]
        have hrest : 0 ≤ finSum (fun r : Fin 11 => if r = j then 0 else ind (badArr r) (k.val + 1)) := by
          have : ∀ {m : Nat} (f : Fin m → Int), (∀ i, 0 ≤ f i) → 0 ≤ finSum f := by
            intro m f hf; induction m with
            | zero => exact Int.le_refl 0
            | succ n ihn =>
              simp only [finSum]
              have a := ihn (fun i => f i.castSucc) (fun i => hf i.castSucc)
              have b := hf ⟨n, Nat.lt_succ_self n⟩
              omega
          apply this; intro r; by_cases hr : r = j <;> simp [hr, hpos r]
        rw [hsplit, finSum_int_ite_eq j, h1]; omega
      rcases hk with h | h | h | h | h | h | h | h | h | h | h
      · exact hfrom ⟨0, by omega⟩ h.symm
      · exact hfrom ⟨1, by omega⟩ h.symm
      · exact hfrom ⟨2, by omega⟩ h.symm
      · exact hfrom ⟨3, by omega⟩ h.symm
      · exact hfrom ⟨4, by omega⟩ h.symm
      · exact hfrom ⟨5, by omega⟩ h.symm
      · exact hfrom ⟨6, by omega⟩ h.symm
      · exact hfrom ⟨7, by omega⟩ h.symm
      · exact hfrom ⟨8, by omega⟩ h.symm
      · exact hfrom ⟨9, by omega⟩ h.symm
      · exact hfrom ⟨10, by omega⟩ h.symm
    have hsum_le : ∀ {m : Nat} (f g : Fin m → Int), (∀ i, f i ≤ g i) → finSum f ≤ finSum g := by
      intro m f g hfg; induction m with
      | zero => exact Int.le_refl 0
      | succ n ihn =>
        simp only [finSum]
        have a := ihn (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => hfg i.castSucc)
        have b := hfg ⟨n, Nat.lt_succ_self n⟩
        omega
    have hgood : ∃ k : Nat, 1 ≤ k ∧ k ≤ 12 ∧ ¬bad k := by
      by_cases b1 : bad 1
      · by_cases b2 : bad 2
        · by_cases b3 : bad 3
          · by_cases b4 : bad 4
            · by_cases b5 : bad 5
              · by_cases b6 : bad 6
                · by_cases b7 : bad 7
                  · by_cases b8 : bad 8
                    · by_cases b9 : bad 9
                      · by_cases b10 : bad 10
                        · by_cases b11 : bad 11
                          · by_cases b12 : bad 12
                            · have hall : ∀ k : Fin 12, bad (k.val + 1) := by
                                intro ⟨kv, kh⟩
                                match kv, kh with
                                | 0, _ => exact b1 | 1, _ => exact b2 | 2, _ => exact b3 | 3, _ => exact b4
                                | 4, _ => exact b5 | 5, _ => exact b6 | 6, _ => exact b7 | 7, _ => exact b8
                                | 8, _ => exact b9 | 9, _ => exact b10 | 10, _ => exact b11 | 11, _ => exact b12
                              have hL : finSum (fun _ : Fin 12 => (1 : Int)) ≤
                                  finSum (fun k : Fin 12 => finSum (fun j : Fin 11 => ind (badArr j) (k.val + 1))) :=
                                hsum_le _ _ (fun k => hge k (hall k))
                              have hR : finSum (fun j : Fin 11 => finSum (fun k : Fin 12 => ind (badArr j) (k.val + 1))) ≤
                                  finSum (fun _ : Fin 11 => (1 : Int)) :=
                                hsum_le _ _ (fun j => hle (badArr j))
                              have hsw := finSum_int_swap (fun k : Fin 12 => fun j : Fin 11 => ind (badArr j) (k.val + 1))
                              have hc12 : finSum (fun _ : Fin 12 => (1 : Int)) = 12 := rfl
                              have hc11 : finSum (fun _ : Fin 11 => (1 : Int)) = 11 := rfl
                              omega
                            · exact ⟨12, by omega, by omega, b12⟩
                          · exact ⟨11, by omega, by omega, b11⟩
                        · exact ⟨10, by omega, by omega, b10⟩
                      · exact ⟨9, by omega, by omega, b9⟩
                    · exact ⟨8, by omega, by omega, b8⟩
                  · exact ⟨7, by omega, by omega, b7⟩
                · exact ⟨6, by omega, by omega, b6⟩
              · exact ⟨5, by omega, by omega, b5⟩
            · exact ⟨4, by omega, by omega, b4⟩
          · exact ⟨3, by omega, by omega, b3⟩
        · exact ⟨2, by omega, by omega, b2⟩
      · exact ⟨1, by omega, by omega, b1⟩
    rcases hgood with ⟨k, hk1, hk12, hnb⟩
    refine ⟨⟨k, by omega⟩, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro h; have := congrArg Fin.val h; simp at this; omega
    · intro h; apply hnb; left; exact congrArg Fin.val h
    · intro h; apply hnb; right; left; exact h
    · intro h; apply hnb; right; right; left; exact h
    · intro h; apply hnb; right; right; right; left; exact h
    · intro h; apply hnb; right; right; right; right; left; exact h
    · intro h; apply hnb; right; right; right; right; right; left; exact h
    · intro h; apply hnb; right; right; right; right; right; right; left; exact h
    · intro h; apply hnb; right; right; right; right; right; right; right; left; exact h
    · intro h; apply hnb; right; right; right; right; right; right; right; right; left; exact h
    · intro h; apply hnb; right; right; right; right; right; right; right; right; right; left; exact h
    · intro h; apply hnb; right; right; right; right; right; right; right; right; right; right; exact h
  rcases hv_ex with ⟨v, hv0, hvu, hvf1, hvf2, hvf3, hvf4, hvf5, hvg1, hvg2, hvg3, hvg4, hvg5⟩
  have hcheck_j : ∀ j : Fin 16, j ≠ a →
      u.val ≠ (a.val ^^^ j.val) → v.val ≠ (a.val ^^^ j.val) → v.val ≠ ((a.val ^^^ j.val) ^^^ u.val) →
      twoFlatRM2 a u v j = false := by
    have haux : ∀ p q r x : Fin 16,
        x ≠ p → q.val ≠ (p.val ^^^ x.val) → r.val ≠ (p.val ^^^ x.val) → r.val ≠ ((p.val ^^^ x.val) ^^^ q.val) →
        twoFlatRM2 p q r x = false := by
      intro p q r x hxp hq hr hru
      have e1 : (x.val == p.val) = false := by
        cases h : (x.val == p.val)
        · rfl
        · exfalso; exact hxp (Fin.ext (eq_of_beq h))
      have e2 : (x.val == (p.val ^^^ q.val)) = false := by
        cases h : (x.val == (p.val ^^^ q.val))
        · rfl
        · exfalso; apply hq
          have heq : x.val = p.val ^^^ q.val := eq_of_beq h
          rw [heq, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
      have e3 : (x.val == (p.val ^^^ r.val)) = false := by
        cases h : (x.val == (p.val ^^^ r.val))
        · rfl
        · exfalso; apply hr
          have heq : x.val = p.val ^^^ r.val := eq_of_beq h
          rw [heq, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
      have e4 : (x.val == (p.val ^^^ q.val ^^^ r.val)) = false := by
        cases h : (x.val == (p.val ^^^ q.val ^^^ r.val))
        · rfl
        · exfalso; apply hru
          have heq : x.val = p.val ^^^ q.val ^^^ r.val := eq_of_beq h
          rw [heq, ← Nat.xor_assoc p.val (p.val ^^^ q.val) r.val,
              ← Nat.xor_assoc p.val p.val q.val, Nat.xor_self, Nat.zero_xor,
              Nat.xor_comm q.val r.val, Nat.xor_assoc r.val q.val q.val, Nat.xor_self, Nat.xor_zero]
      unfold twoFlatRM2; rw [e1, e2, e3, e4]; rfl
    exact fun j hja hqu hrv hrvu => haux a u v j hja hqu hrv hrvu
  refine ⟨u, v, hu0, hv0, Ne.symm hvu, ?_,
    hcheck_j j1 h1 hu1 hvf1 hvg1, hcheck_j j2 h2 hu2 hvf2 hvg2,
    hcheck_j j3 h3 hu3 hvf3 hvg3, hcheck_j j4 h4 hu4 hvf4 hvg4,
    hcheck_j j5 h5 hu5 hvf5 hvg5⟩
  unfold twoFlatRM2; simp

/-- `RM(2, 4)` sign-flip invariance derives `EvenMult6` for `BW_16` tensors (zero assumed `EvenMult6`)! -/
theorem rm2_sign_flips_kill_odd_mult6_bw16
    (T : Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hsign : ∀ s : Fin 16 → Bool, InRM2 s →
      ∀ i1 i2 i3 i4 i5 i6,
        signVal (K := K) (s i1) * signVal (s i2) * signVal (s i3) *
        signVal (s i4) * signVal (s i5) * signVal (s i6) *
        T i1 i2 i3 i4 i5 i6 = T i1 i2 i3 i4 i5 i6) :
    EvenMult6 T := by
  intro i1 i2 i3 i4 i5 i6 ⟨a, hodd⟩
  have hlt_d0 : (a.val ^^^ 1) < 16 := by
    have h : ∀ p : Fin 16, (p.val ^^^ 1) < 16 := by decide
    exact h a
  let d0 : Fin 16 := ⟨a.val ^^^ 1, hlt_d0⟩
  have hd0 : d0 ≠ a := by
    have : ∀ p : Fin 16, (p.val ^^^ 1) ≠ p.val := by decide
    intro h; exact this a (congrArg Fin.val h)
  let pick (x : Fin 16) : Fin 16 := if x = a then d0 else x
  have hpick_ne : ∀ x : Fin 16, pick x ≠ a := by
    intro x; dsimp only [pick]; by_cases h : x = a <;> simp [h, hd0]
  have hpick_or : ∀ x : Fin 16, x = a ∨ x = pick x := by
    intro x; dsimp only [pick]; by_cases h : x = a
    · left; exact h
    · right; simp [h]
  have from5 : ∀ (j1 j2 j3 j4 j5 : Fin 16),
      j1 ≠ a → j2 ≠ a → j3 ≠ a → j4 ≠ a → j5 ≠ a →
      (i1 = a ∨ i1 = j1 ∨ i1 = j2 ∨ i1 = j3 ∨ i1 = j4 ∨ i1 = j5) →
      (i2 = a ∨ i2 = j1 ∨ i2 = j2 ∨ i2 = j3 ∨ i2 = j4 ∨ i2 = j5) →
      (i3 = a ∨ i3 = j1 ∨ i3 = j2 ∨ i3 = j3 ∨ i3 = j4 ∨ i3 = j5) →
      (i4 = a ∨ i4 = j1 ∨ i4 = j2 ∨ i4 = j3 ∨ i4 = j4 ∨ i4 = j5) →
      (i5 = a ∨ i5 = j1 ∨ i5 = j2 ∨ i5 = j3 ∨ i5 = j4 ∨ i5 = j5) →
      (i6 = a ∨ i6 = j1 ∨ i6 = j2 ∨ i6 = j3 ∨ i6 = j4 ∨ i6 = j5) →
      ∃ s : Fin 16 → Bool, InRM2 s ∧
        s i1 = decide (i1 = a) ∧ s i2 = decide (i2 = a) ∧ s i3 = decide (i3 = a) ∧
        s i4 = decide (i4 = a) ∧ s i5 = decide (i5 = a) ∧ s i6 = decide (i6 = a) := by
    intro j1 j2 j3 j4 j5 h1 h2 h3 h4 h5 c1 c2 c3 c4 c5 c6
    rcases exists_disjoint_2flat_fin16 a j1 j2 j3 j4 j5 h1 h2 h3 h4 h5 with
      ⟨u, v, hu, hv, huv, ha, hj1, hj2, hj3, hj4, hj5⟩
    have eval_one : ∀ x : Fin 16,
        (x = a ∨ x = j1 ∨ x = j2 ∨ x = j3 ∨ x = j4 ∨ x = j5) →
        twoFlatRM2 a u v x = decide (x = a) := by
      intro x hx
      rcases hx with rfl | rfl | rfl | rfl | rfl | rfl
      · simp [ha]
      · simp [h1, hj1]
      · simp [h2, hj2]
      · simp [h3, hj3]
      · simp [h4, hj4]
      · simp [h5, hj5]
    exact ⟨twoFlatRM2 a u v, twoFlatRM2_in_RM2 a u v hu hv huv,
      eval_one i1 c1, eval_one i2 c2, eval_one i3 c3, eval_one i4 c4, eval_one i5 c5, eval_one i6 c6⟩
  have hflat : ∃ s : Fin 16 → Bool, InRM2 s ∧
      s i1 = decide (i1 = a) ∧ s i2 = decide (i2 = a) ∧ s i3 = decide (i3 = a) ∧
      s i4 = decide (i4 = a) ∧ s i5 = decide (i5 = a) ∧ s i6 = decide (i6 = a) := by
    have p1 := hpick_or i1; have p2 := hpick_or i2; have p3 := hpick_or i3
    have p4 := hpick_or i4; have p5 := hpick_or i5; have p6 := hpick_or i6
    by_cases e1 : i1 = a
    · exact from5 (pick i2) (pick i3) (pick i4) (pick i5) (pick i6)
        (hpick_ne i2) (hpick_ne i3) (hpick_ne i4) (hpick_ne i5) (hpick_ne i6)
        (Or.inl e1)
        (p2.elim Or.inl (fun h => Or.inr (Or.inl h)))
        (p3.elim Or.inl (fun h => Or.inr (Or.inr (Or.inl h))))
        (p4.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inl h)))))
        (p5.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))))
        (p6.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h))))))
    by_cases e2 : i2 = a
    · exact from5 (pick i1) (pick i3) (pick i4) (pick i5) (pick i6)
        (hpick_ne i1) (hpick_ne i3) (hpick_ne i4) (hpick_ne i5) (hpick_ne i6)
        (p1.elim Or.inl (fun h => Or.inr (Or.inl h)))
        (Or.inl e2)
        (p3.elim Or.inl (fun h => Or.inr (Or.inr (Or.inl h))))
        (p4.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inl h)))))
        (p5.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))))
        (p6.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h))))))
    by_cases e3 : i3 = a
    · exact from5 (pick i1) (pick i2) (pick i4) (pick i5) (pick i6)
        (hpick_ne i1) (hpick_ne i2) (hpick_ne i4) (hpick_ne i5) (hpick_ne i6)
        (p1.elim Or.inl (fun h => Or.inr (Or.inl h)))
        (p2.elim Or.inl (fun h => Or.inr (Or.inr (Or.inl h))))
        (Or.inl e3)
        (p4.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inl h)))))
        (p5.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))))
        (p6.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h))))))
    by_cases e4 : i4 = a
    · exact from5 (pick i1) (pick i2) (pick i3) (pick i5) (pick i6)
        (hpick_ne i1) (hpick_ne i2) (hpick_ne i3) (hpick_ne i5) (hpick_ne i6)
        (p1.elim Or.inl (fun h => Or.inr (Or.inl h)))
        (p2.elim Or.inl (fun h => Or.inr (Or.inr (Or.inl h))))
        (p3.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inl h)))))
        (Or.inl e4)
        (p5.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))))
        (p6.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h))))))
    by_cases e5 : i5 = a
    · exact from5 (pick i1) (pick i2) (pick i3) (pick i4) (pick i6)
        (hpick_ne i1) (hpick_ne i2) (hpick_ne i3) (hpick_ne i4) (hpick_ne i6)
        (p1.elim Or.inl (fun h => Or.inr (Or.inl h)))
        (p2.elim Or.inl (fun h => Or.inr (Or.inr (Or.inl h))))
        (p3.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inl h)))))
        (p4.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))))
        (Or.inl e5)
        (p6.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h))))))
    by_cases e6 : i6 = a
    · exact from5 (pick i1) (pick i2) (pick i3) (pick i4) (pick i5)
        (hpick_ne i1) (hpick_ne i2) (hpick_ne i3) (hpick_ne i4) (hpick_ne i5)
        (p1.elim Or.inl (fun h => Or.inr (Or.inl h)))
        (p2.elim Or.inl (fun h => Or.inr (Or.inr (Or.inl h))))
        (p3.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inl h)))))
        (p4.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h))))))
        (p5.elim Or.inl (fun h => Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h))))))
        (Or.inl e6)
    simp [e1, e2, e3, e4, e5, e6] at hodd
  rcases hflat with ⟨s, hs_rm2, hs1, hs2, hs3, hs4, hs5, hs6⟩
  have hinv := hsign s hs_rm2 i1 i2 i3 i4 i5 i6
  rw [hs1, hs2, hs3, hs4, hs5, hs6] at hinv
  repeat rw [signVal_xor] at hinv
  have hxor_true :
      xor (xor (xor (xor (xor (decide (i1 = a)) (decide (i2 = a))) (decide (i3 = a)))
        (decide (i4 = a))) (decide (i5 = a))) (decide (i6 = a)) = true := by
    by_cases c1 : i1 = a <;> by_cases c2 : i2 = a <;> by_cases c3 : i3 = a <;>
    by_cases c4 : i4 = a <;> by_cases c5 : i5 = a <;> by_cases c6 : i6 = a <;> simp_all
  rw [hxor_true] at hinv
  simp only [signVal, ↓reduceIte] at hinv
  exact signVal_mul_neg hinv

/-- Sign-flip elimination lemma for `E_8`: even-weight sign flips (weight 2) kill all odd-mult tuples of degree ≤ 6! -/
def flipPair {d : Nat} (a b : Fin d) : Fin d → Bool :=
  fun i => decide (i = a ∨ i = b)

theorem exists_unused_fin8 (i1 i2 i3 i4 i5 i6 : Fin 8) :
    ∃ b : Fin 8, b ≠ i1 ∧ b ≠ i2 ∧ b ≠ i3 ∧ b ≠ i4 ∧ b ≠ i5 ∧ b ≠ i6 := by
  let a1 := i1.val; let a2 := i2.val; let a3 := i3.val
  let a4 := i4.val; let a5 := i5.val; let a6 := i6.val
  have hmiss : ∃ k : Nat, k < 8 ∧ k ≠ a1 ∧ k ≠ a2 ∧ k ≠ a3 ∧ k ≠ a4 ∧ k ≠ a5 ∧ k ≠ a6 := by
    let ind (x k : Nat) : Nat := if x == k then 1 else 0
    have hit_le_1 : ∀ x : Nat,
        ind x 0 + ind x 1 + ind x 2 + ind x 3 + ind x 4 + ind x 5 + ind x 6 ≤ 1 := by
      intro x; dsimp only [ind]; cases Nat.decEq x 0 <;> cases Nat.decEq x 1 <;>
      cases Nat.decEq x 2 <;> cases Nat.decEq x 3 <;> cases Nat.decEq x 4 <;>
      cases Nat.decEq x 5 <;> cases Nat.decEq x 6 <;> simp_all
    by_cases h0 : 0 ≠ a1 ∧ 0 ≠ a2 ∧ 0 ≠ a3 ∧ 0 ≠ a4 ∧ 0 ≠ a5 ∧ 0 ≠ a6
    · exact ⟨0, by omega, h0⟩
    by_cases h1 : 1 ≠ a1 ∧ 1 ≠ a2 ∧ 1 ≠ a3 ∧ 1 ≠ a4 ∧ 1 ≠ a5 ∧ 1 ≠ a6
    · exact ⟨1, by omega, h1⟩
    by_cases h2 : 2 ≠ a1 ∧ 2 ≠ a2 ∧ 2 ≠ a3 ∧ 2 ≠ a4 ∧ 2 ≠ a5 ∧ 2 ≠ a6
    · exact ⟨2, by omega, h2⟩
    by_cases h3 : 3 ≠ a1 ∧ 3 ≠ a2 ∧ 3 ≠ a3 ∧ 3 ≠ a4 ∧ 3 ≠ a5 ∧ 3 ≠ a6
    · exact ⟨3, by omega, h3⟩
    by_cases h4 : 4 ≠ a1 ∧ 4 ≠ a2 ∧ 4 ≠ a3 ∧ 4 ≠ a4 ∧ 4 ≠ a5 ∧ 4 ≠ a6
    · exact ⟨4, by omega, h4⟩
    by_cases h5 : 5 ≠ a1 ∧ 5 ≠ a2 ∧ 5 ≠ a3 ∧ 5 ≠ a4 ∧ 5 ≠ a5 ∧ 5 ≠ a6
    · exact ⟨5, by omega, h5⟩
    by_cases h6 : 6 ≠ a1 ∧ 6 ≠ a2 ∧ 6 ≠ a3 ∧ 6 ≠ a4 ∧ 6 ≠ a5 ∧ 6 ≠ a6
    · exact ⟨6, by omega, h6⟩
    have ge1 : ∀ k : Nat, ¬(k ≠ a1 ∧ k ≠ a2 ∧ k ≠ a3 ∧ k ≠ a4 ∧ k ≠ a5 ∧ k ≠ a6) →
        1 ≤ ind a1 k + ind a2 k + ind a3 k + ind a4 k + ind a5 k + ind a6 k := by
      intro k hk; dsimp only [ind]
      by_cases e1 : a1 = k; · simp [e1]; omega
      by_cases e2 : a2 = k; · simp [e2]; omega
      by_cases e3 : a3 = k; · simp [e3]; omega
      by_cases e4 : a4 = k; · simp [e4]; omega
      by_cases e5 : a5 = k; · simp [e5]; omega
      by_cases e6 : a6 = k; · simp [e6]
      exact False.elim (hk ⟨Ne.symm e1, Ne.symm e2, Ne.symm e3, Ne.symm e4, Ne.symm e5, Ne.symm e6⟩)
    have g0 := ge1 0 h0; have g1 := ge1 1 h1; have g2 := ge1 2 h2; have g3 := ge1 3 h3
    have g4 := ge1 4 h4; have g5 := ge1 5 h5; have g6 := ge1 6 h6
    have s1 := hit_le_1 a1; have s2 := hit_le_1 a2; have s3 := hit_le_1 a3
    have s4 := hit_le_1 a4; have s5 := hit_le_1 a5; have s6 := hit_le_1 a6
    omega
  rcases hmiss with ⟨k, hk, h1, h2, h3, h4, h5, h6⟩
  refine ⟨⟨k, hk⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    (intro heq; have hval := congrArg Fin.val heq; simp only [a1, a2, a3, a4, a5, a6] at *; omega)

theorem even_sign_flips_kill_odd_mult6_e8
    (T : Fin 8 → Fin 8 → Fin 8 → Fin 8 → Fin 8 → Fin 8 → K)
    (hsign : ∀ a b : Fin 8, a ≠ b →
      ∀ i1 i2 i3 i4 i5 i6,
        signVal (K := K) (flipPair a b i1) * signVal (flipPair a b i2) *
        signVal (flipPair a b i3) * signVal (flipPair a b i4) *
        signVal (flipPair a b i5) * signVal (flipPair a b i6) *
        T i1 i2 i3 i4 i5 i6 = T i1 i2 i3 i4 i5 i6) :
    EvenMult6 T := by
  intro i1 i2 i3 i4 i5 i6 ⟨a, hodd⟩
  rcases exists_unused_fin8 i1 i2 i3 i4 i5 i6 with ⟨b, hb1, hb2, hb3, hb4, hb5, hb6⟩
  have hab : a ≠ b := by
    intro heq; subst heq
    simp [Ne.symm hb1, Ne.symm hb2, Ne.symm hb3, Ne.symm hb4, Ne.symm hb5, Ne.symm hb6] at hodd
  have hs := hsign a b hab i1 i2 i3 i4 i5 i6
  have hf : ∀ x : Fin 8, b ≠ x → flipPair a b x = decide (x = a) := by
    intro x hbx; unfold flipPair
    have hxb : x ≠ b := fun h => hbx h.symm
    simp [hxb]
  rw [hf i1 hb1, hf i2 hb2, hf i3 hb3, hf i4 hb4, hf i5 hb5, hf i6 hb6] at hs
  repeat rw [signVal_xor] at hs
  have hxor_true :
      xor (xor (xor (xor (xor (decide (i1 = a)) (decide (i2 = a))) (decide (i3 = a)))
        (decide (i4 = a))) (decide (i5 = a))) (decide (i6 = a)) = true := by
    by_cases c1 : i1 = a <;> by_cases c2 : i2 = a <;> by_cases c3 : i3 = a <;>
    by_cases c4 : i4 = a <;> by_cases c5 : i5 = a <;> by_cases c6 : i6 = a <;>
    simp_all
  rw [hxor_true] at hs
  simp only [signVal, ↓reduceIte] at hs
  exact signVal_mul_neg hs

/-- Theorem 1.1 (Algebraic Sufficiency for `D_4` / `W(F_4)` Degree-4 Isotropy):
    Any symmetric degree-4 tensor satisfying `EvenMult4`, `Trans2On4`, and `H4`-invariance
    (all preserved by `Aut(2*D_4)` as proved above) is strictly isotropic (`c4 * ‖u‖^4`). -/
theorem d4_spherical_5_design_isotropy
    (T4 : Fin 4 → Fin 4 → Fin 4 → Fin 4 → K)
    (hs : Sym4 T4) (he : EvenMult4 T4) (ht : Trans2On4 T4)
    (hH4 : ∀ u : Fin 4 → K, moment4 T4 (H4 u) = moment4 T4 u) :
    ∃ c4 : K, ∀ u : Fin 4 → K, moment4 T4 u = c4 * (normSq u) ^ 2 := by
  let A : K := T4 0 0 0 0
  let B : K := T4 0 0 1 1
  have hform : ∀ u : Fin 4 → K, moment4 T4 u = 3 * B * (normSq u) ^ 2 + (A - 3 * B) * sumPow4 u :=
    fun u => moment4_of_even_trans (by omega) T4 hs he ht u
  let e0 : Fin 4 → K := fun i => if i = 0 then 1 else 0
  have heq := hH4 e0
  rw [hform (H4 e0), hform e0, H4_orth e0] at heq
  have hs4_e0 : sumPow4 e0 = 1 := by unfold sumPow4; rw [finSum_4]; dsimp only [e0]; grind
  have hs4_H4 : sumPow4 (H4 e0) = (1 : K) / 4 := by
    unfold sumPow4; rw [finSum_4]; dsimp only [H4, e0]; grind
  rw [hs4_e0, hs4_H4] at heq
  have hAB : A - 3 * B = 0 := eq_zero_of_mul_nat_eq_zero 3 (by omega) (by clear hH4 hform; grind)
  refine ⟨3 * B, fun u => ?_⟩
  rw [hform u, hAB]; grind

/-- Theorem 1.2: `D_4` BREAKS at Degree 6 — explicit `W(F_4)`-invariant degree-6 polynomial `I6_F4`. -/
def I6_F4 (u : Fin 4 → K) : K := 4 * sumPow6 u - 5 * normSq u * sumPow4 u

theorem d4_deg6_invariant_H4 (u : Fin 4 → K) : I6_F4 (H4 u) = I6_F4 u := by
  unfold I6_F4 sumPow6 sumPow4 normSq
  rw [finSum_4, finSum_4, finSum_4, finSum_4, finSum_4, finSum_4]
  dsimp only [H4]; grind

theorem d4_deg6_anisotropy_witness :
    let e0 : Fin 4 → K := fun i => if i = 0 then 1 else 0
    let rt : Fin 4 → K := fun i => if i = 0 ∨ i = 1 then 1 else 0
    I6_F4 e0 / (normSq e0) ^ 3 = -1 ∧
    I6_F4 rt / (normSq rt) ^ 3 = -(3 : K) / 2 ∧
    I6_F4 e0 / (normSq e0) ^ 3 ≠ I6_F4 rt / (normSq rt) ^ 3 := by
  intro e0 rt
  have h1 : I6_F4 e0 / (normSq e0) ^ 3 = -1 := by
    unfold I6_F4 sumPow6 sumPow4 normSq
    rw [finSum_4, finSum_4, finSum_4]; dsimp only [e0]; grind
  have h2 : I6_F4 rt / (normSq rt) ^ 3 = -(3 : K) / 2 := by
    unfold I6_F4 sumPow6 sumPow4 normSq
    rw [finSum_4, finSum_4, finSum_4]; dsimp only [rt]; grind
  refine ⟨h1, h2, ?_⟩
  rw [h1, h2]
  intro h
  have h0 : (1 : K) = 0 := by grind
  exact ofNat_ne_zero (K := K) 1 (by omega) h0

/-- Theorem 1.3a & 1.3b (Algebraic Sufficiency for `E_8` / `W(E_8)` Degree-4 & Degree-6 Isotropy):
    Derives `EvenMult6` from weight-2 sign flips (`flipPairInt_preserves_E8`) and eliminates all
    anisotropic invariants using `QE8` (`QE8Int_preserves_E8`, `QE8Int_involutive`). -/
theorem e8_spherical_7_design_isotropy_deg4
    (T4 : Fin 8 → Fin 8 → Fin 8 → Fin 8 → K)
    (hs : Sym4 T4) (he : EvenMult4 T4) (ht : Trans2On4 T4)
    (hQ : ∀ u : Fin 8 → K, moment4 T4 (QE8 u) = moment4 T4 u) :
    ∃ c4 : K, ∀ u : Fin 8 → K, moment4 T4 u = c4 * (normSq u) ^ 2 := by
  let A : K := T4 0 0 0 0
  let B : K := T4 0 0 1 1
  have hform : ∀ u : Fin 8 → K, moment4 T4 u = 3 * B * (normSq u) ^ 2 + (A - 3 * B) * sumPow4 u :=
    fun u => moment4_of_even_trans (by omega) T4 hs he ht u
  let e0 : Fin 8 → K := fun i => if i = 0 then 1 else 0
  have heq := hQ e0
  rw [hform (QE8 e0), hform e0, QE8_orth e0] at heq
  have hs4_e0 : sumPow4 e0 = 1 := by unfold sumPow4; rw [finSum_8]; dsimp only [e0]; grind
  have hs4_Q : sumPow4 (QE8 e0) = (1 : K) / 4 := by
    unfold sumPow4; rw [finSum_8]; dsimp only [QE8, e0]; grind
  rw [hs4_e0, hs4_Q] at heq
  have hAB : A - 3 * B = 0 := eq_zero_of_mul_nat_eq_zero 3 (by omega) (by clear hQ hform; grind)
  refine ⟨3 * B, fun u => ?_⟩
  rw [hform u, hAB]; grind

theorem sumPow6_QE8_e04 {K : Type} [Field K] [IsCharP K 0] :
    sumPow6 (QE8 (K := K) (fun i => if i = 0 ∨ i = 4 then 1 else 0)) = (1 : K) / 8 := by
  have h2i : (2 : K)⁻¹ * 2 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 2 (by omega))
  have h8i : (8 : K)⁻¹ * 8 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 8 (by omega))
  unfold sumPow6; rw [finSum_8]; simp [QE8]; grind

theorem e8_spherical_7_design_isotropy_deg6
    (T6 : Fin 8 → Fin 8 → Fin 8 → Fin 8 → Fin 8 → Fin 8 → K)
    (hs : Sym6 T6)
    (hsign : ∀ a b : Fin 8, a ≠ b →
      ∀ i1 i2 i3 i4 i5 i6,
        signVal (K := K) (flipPair a b i1) * signVal (flipPair a b i2) *
        signVal (flipPair a b i3) * signVal (flipPair a b i4) *
        signVal (flipPair a b i5) * signVal (flipPair a b i6) *
        T6 i1 i2 i3 i4 i5 i6 = T6 i1 i2 i3 i4 i5 i6)
    (ht : Trans3On6 T6)
    (hQ : ∀ u : Fin 8 → K, moment6 T6 (QE8 u) = moment6 T6 u) :
    ∃ c6 : K, ∀ u : Fin 8 → K, moment6 T6 u = c6 * (normSq u) ^ 3 := by
  have he : EvenMult6 T6 := even_sign_flips_kill_odd_mult6_e8 T6 hsign
  let A : K := T6 0 0 0 0 0 0
  let B : K := T6 0 0 0 0 1 1
  let C : K := T6 0 0 1 1 2 2
  let b2 : K := 15 * B - 45 * C
  let b3 : K := A - 15 * B + 30 * C
  have hform : ∀ u : Fin 8 → K,
      moment6 T6 u = 15 * C * (normSq u) ^ 3 + b2 * (normSq u) * (sumPow4 u) + b3 * (sumPow6 u) :=
    fun u => moment6_of_even_trans (by omega) T6 hs he ht u
  let e0 : Fin 8 → K := fun i => if i = 0 then 1 else 0
  let e04 : Fin 8 → K := fun i => if i = 0 ∨ i = 4 then 1 else 0
  have heq1 := hQ e0
  rw [hform (QE8 e0), hform e0, QE8_orth e0] at heq1
  have heq2 := hQ e04
  rw [hform (QE8 e04), hform e04, QE8_orth e04] at heq2
  have h2i : (2 : K)⁻¹ * 2 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 2 (by omega))
  have h4i : (4 : K)⁻¹ * 4 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 4 (by omega))
  have h8i : (8 : K)⁻¹ * 8 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 8 (by omega))
  have h16i : (16 : K)⁻¹ * 16 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 16 (by omega))
  have hn1 : normSq e0 = 1 := by clear hQ hform; unfold normSq; rw [finSum_8]; simp [e0]; grind
  have hs4_1 : sumPow4 e0 = 1 := by clear hQ hform; unfold sumPow4; rw [finSum_8]; simp [e0]; grind
  have hs4_Q1 : sumPow4 (QE8 e0) = (1 : K) / 4 := by
    clear hQ hform; unfold sumPow4; rw [finSum_8]; simp [QE8, e0]; grind
  have hs6_1 : sumPow6 e0 = 1 := by clear hQ hform; unfold sumPow6; rw [finSum_8]; simp [e0]; grind
  have hs6_Q1 : sumPow6 (QE8 e0) = (1 : K) / 16 := by
    clear hQ hform; unfold sumPow6; rw [finSum_8]; simp [QE8, e0]; grind
  have hn2 : normSq e04 = 2 := by clear hQ hform; unfold normSq; rw [finSum_8]; simp [e04]; grind
  have hs4_2 : sumPow4 e04 = 2 := by clear hQ hform; unfold sumPow4; rw [finSum_8]; simp [e04]; grind
  have hs4_Q2 : sumPow4 (QE8 e04) = (1 : K) / 2 := by
    clear hQ hform; unfold sumPow4; rw [finSum_8]; simp [QE8, e04]; grind
  have hs6_2 : sumPow6 e04 = 2 := by clear hQ hform; unfold sumPow6; rw [finSum_8]; simp [e04]; grind
  have hs6_Q2 : sumPow6 (QE8 e04) = (1 : K) / 8 := sumPow6_QE8_e04
  rw [hn1, hs4_1, hs4_Q1, hs6_1, hs6_Q1] at heq1
  rw [hn2, hs4_2, hs4_Q2, hs6_2, hs6_Q2] at heq2
  clear hQ hform
  have hb2 : b2 = 0 := eq_zero_of_mul_nat_eq_zero 45 (by omega) (by grind)
  have hb3 : b3 = 0 := eq_zero_of_mul_nat_eq_zero 15 (by omega) (by grind)
  refine ⟨15 * C, fun u => ?_⟩
  rw [moment6_of_even_trans (by omega) T6 hs he ht u]
  change 15 * C * (normSq u) ^ 3 + b2 * (normSq u) * (sumPow4 u) + b3 * (sumPow6 u) = 15 * C * (normSq u) ^ 3
  rw [hb2, hb3]; grind

/-- Fast helper evaluations of `H16 e0` and `H16 e01` without expanding 256 terms inside `grind`. -/
theorem popParity4_and1 (n : Fin 16) : popParity4 (n.val &&& 1) = ((n.val &&& 1) == 1) := by
  revert n; decide

theorem H16_e0_eval {K : Type} [Field K] (i : Fin 16) :
    H16 (K := K) (fun j => if j = 0 then 1 else 0) i = 1 / 4 := by
  unfold H16
  have hinner : finSum (fun j : Fin 16 =>
      (if popParity4 (i.val &&& j.val) then (-1 : K) else 1) * (if j = 0 then 1 else 0)) = 1 := by
    have : (fun j : Fin 16 =>
        (if popParity4 (i.val &&& j.val) then (-1 : K) else 1) * (if j = 0 then 1 else 0)) =
        (fun j : Fin 16 => if j = 0 then (1 : K) else 0) := by
      funext j
      by_cases hj : j = 0
      · subst j; simp [popParity4]; grind
      · simp [hj]; grind
    rw [this, finSum_ite_eq 0 (fun _ => (1 : K))]
  rw [hinner]

theorem natK_16 {K : Type} [Field K] : natK (K := K) 16 = 16 := by
  unfold natK; exact (Semiring.ofNat_eq_natCast 16).symm

theorem H16_e01_eval {K : Type} [Field K] [IsCharP K 0] (i : Fin 16) :
    H16 (K := K) (fun j => if j = 0 ∨ j = 1 then 1 else 0) i =
      if (i.val &&& 1) == 1 then 0 else 1 / 2 := by
  have h2i : (2 : K)⁻¹ * 2 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 2 (by omega))
  have h4i : (4 : K)⁻¹ * 4 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 4 (by omega))
  unfold H16
  have hinner : finSum (fun j : Fin 16 =>
      (if popParity4 (i.val &&& j.val) then (-1 : K) else 1) * (if j = 0 ∨ j = 1 then 1 else 0)) =
      if (i.val &&& 1) == 1 then 0 else 2 := by
    have : (fun j : Fin 16 =>
        (if popParity4 (i.val &&& j.val) then (-1 : K) else 1) * (if j = 0 ∨ j = 1 then 1 else 0)) =
        (fun j : Fin 16 =>
          (if j = 0 then (1 : K) else 0) +
          (if j = 1 then (if (i.val &&& 1) == 1 then (-1 : K) else 1) else 0)) := by
      funext j
      by_cases hj0 : j = 0
      · subst j; simp [popParity4]; grind
      · by_cases hj1 : j = 1
        · subst j
          have h1v : (1 : Fin 16).val = 1 := rfl
          have hp := popParity4_and1 i
          rw [h1v, hp]; simp only [hj0, ↓reduceIte]; grind
        · simp [hj0, hj1]; grind
    rw [this, finSum_add, finSum_ite_eq 0 (fun _ => (1 : K)),
        finSum_ite_eq 1 (fun _ => if (i.val &&& 1) == 1 then (-1 : K) else 1)]
    cases hbit : ((i.val &&& 1) == 1) <;> simp only [↓reduceIte, Bool.false_eq_true] <;> grind
  rw [hinner]
  cases hbit : ((i.val &&& 1) == 1) <;> simp only [↓reduceIte, Bool.false_eq_true] <;> grind

/-- Exact evaluation of `∑_{i : Fin 16} (if (i.val &&& 1) == 1 then 0 else c) = 8 * c`. -/
theorem finSum_16_even_mask {K : Type} [Field K] (c : K) :
    finSum (fun i : Fin 16 => if (i.val &&& 1) == 1 then (0 : K) else c) = 8 * c := by
  rw [finSum_16]
  have h0 : (((0 : Fin 16).val &&& 1) == 1) = false := rfl
  have h1 : (((1 : Fin 16).val &&& 1) == 1) = true := rfl
  have h2 : (((2 : Fin 16).val &&& 1) == 1) = false := rfl
  have h3 : (((3 : Fin 16).val &&& 1) == 1) = true := rfl
  have h4 : (((4 : Fin 16).val &&& 1) == 1) = false := rfl
  have h5 : (((5 : Fin 16).val &&& 1) == 1) = true := rfl
  have h6 : (((6 : Fin 16).val &&& 1) == 1) = false := rfl
  have h7 : (((7 : Fin 16).val &&& 1) == 1) = true := rfl
  have h8 : (((8 : Fin 16).val &&& 1) == 1) = false := rfl
  have h9 : (((9 : Fin 16).val &&& 1) == 1) = true := rfl
  have h10 : (((10 : Fin 16).val &&& 1) == 1) = false := rfl
  have h11 : (((11 : Fin 16).val &&& 1) == 1) = true := rfl
  have h12 : (((12 : Fin 16).val &&& 1) == 1) = false := rfl
  have h13 : (((13 : Fin 16).val &&& 1) == 1) = true := rfl
  have h14 : (((14 : Fin 16).val &&& 1) == 1) = false := rfl
  have h15 : (((15 : Fin 16).val &&& 1) == 1) = true := rfl
  rw [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15]
  simp only [↓reduceIte, Bool.false_eq_true]; grind

theorem sumPow6_H16_e01 {K : Type} [Field K] [IsCharP K 0] :
    sumPow6 (H16 (K := K) (fun i => if i = 0 ∨ i = 1 then 1 else 0)) = (1 : K) / 8 := by
  have h2i : (2 : K)⁻¹ * 2 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 2 (by omega))
  have h8i : (8 : K)⁻¹ * 8 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 8 (by omega))
  unfold sumPow6
  have hpow : ∀ i : Fin 16,
      (H16 (K := K) (fun j => if j = 0 ∨ j = 1 then 1 else 0) i) ^ 6 =
      if (i.val &&& 1) == 1 then (0 : K) else ((1 : K) / 2) ^ 6 := by
    intro i; rw [H16_e01_eval i]; cases ((i.val &&& 1) == 1) <;> simp <;> grind
  rw [finSum_congr hpow, finSum_16_even_mask]; grind

/-- Theorem 1.4a & 1.4b (Algebraic Sufficiency for `BW_{16}` Degree-4 & Degree-6 Isotropy):
    Uses `H16` (`H16Int_preserves_BW16`, `H16Int_involutive`) to eliminate all degree-4 and
    degree-6 anisotropic invariants; `bw16_spherical_7_design_isotropy_deg6_from_rm2` below
    additionally derives `EvenMult6` directly from `RM(2,4)` sign-flip invariance! -/
theorem bw16_spherical_7_design_isotropy_deg4
    (T4 : Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hs : Sym4 T4) (he : EvenMult4 T4) (ht : Trans2On4 T4)
    (hH : ∀ u : Fin 16 → K, moment4 T4 (H16 u) = moment4 T4 u) :
    ∃ c4 : K, ∀ u : Fin 16 → K, moment4 T4 u = c4 * (normSq u) ^ 2 := by
  let A : K := T4 0 0 0 0
  let B : K := T4 0 0 1 1
  have hform : ∀ u : Fin 16 → K, moment4 T4 u = 3 * B * (normSq u) ^ 2 + (A - 3 * B) * sumPow4 u :=
    fun u => moment4_of_even_trans (by omega) T4 hs he ht u
  let e0 : Fin 16 → K := fun i => if i = 0 then 1 else 0
  have heq := hH e0
  rw [hform (H16 e0), hform e0] at heq
  have h4i : (4 : K)⁻¹ * 4 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 4 (by omega))
  have h16i : (16 : K)⁻¹ * 16 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 16 (by omega))
  have hn_e0 : normSq e0 = 1 := by
    clear hH hform; unfold normSq; rw [finSum_16]; simp [e0]; grind
  have hn_H : normSq (H16 e0) = 1 := by
    clear hH hform; unfold normSq; rw [finSum_congr (fun i => by rw [H16_e0_eval i]), finSum_const, natK_16]; grind
  have hs4_e0 : sumPow4 e0 = 1 := by
    clear hH hform; unfold sumPow4; rw [finSum_16]; simp [e0]; grind
  have hs4_H : sumPow4 (H16 e0) = (1 : K) / 16 := by
    clear hH hform; unfold sumPow4; rw [finSum_congr (fun i => by rw [H16_e0_eval i]), finSum_const, natK_16]; grind
  rw [hn_e0, hn_H, hs4_e0, hs4_H] at heq
  have hAB : A - 3 * B = 0 := eq_zero_of_mul_nat_eq_zero 15 (by omega) (by clear hH hform; grind)
  refine ⟨3 * B, fun u => ?_⟩
  rw [hform u, hAB]; grind

theorem bw16_spherical_7_design_isotropy_deg6
    (T6 : Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hs : Sym6 T6) (he : EvenMult6 T6) (ht : Trans3On6 T6)
    (hH : ∀ u : Fin 16 → K, moment6 T6 (H16 u) = moment6 T6 u) :
    ∃ c6 : K, ∀ u : Fin 16 → K, moment6 T6 u = c6 * (normSq u) ^ 3 := by
  let A : K := T6 0 0 0 0 0 0
  let B : K := T6 0 0 0 0 1 1
  let C : K := T6 0 0 1 1 2 2
  let b2 : K := 15 * B - 45 * C
  let b3 : K := A - 15 * B + 30 * C
  have hform : ∀ u : Fin 16 → K,
      moment6 T6 u = 15 * C * (normSq u) ^ 3 + b2 * (normSq u) * (sumPow4 u) + b3 * (sumPow6 u) :=
    fun u => moment6_of_even_trans (by omega) T6 hs he ht u
  let e0 : Fin 16 → K := fun i => if i = 0 then 1 else 0
  let e01 : Fin 16 → K := fun i => if i = 0 ∨ i = 1 then 1 else 0
  have heq1 := hH e0
  rw [hform (H16 e0), hform e0] at heq1
  have heq2 := hH e01
  rw [hform (H16 e01), hform e01] at heq2
  have h2i : (2 : K)⁻¹ * 2 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 2 (by omega))
  have h4i : (4 : K)⁻¹ * 4 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 4 (by omega))
  have h8i : (8 : K)⁻¹ * 8 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 8 (by omega))
  have h16i : (16 : K)⁻¹ * 16 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 16 (by omega))
  have h256i : (256 : K)⁻¹ * 256 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 256 (by omega))
  have hn1 : normSq e0 = 1 := by clear hH hform; unfold normSq; rw [finSum_16]; simp [e0]; grind
  have hn1H : normSq (H16 e0) = 1 := by
    clear hH hform; unfold normSq; rw [finSum_congr (fun i => by rw [H16_e0_eval i]), finSum_const, natK_16]; grind
  have hs4_1 : sumPow4 e0 = 1 := by clear hH hform; unfold sumPow4; rw [finSum_16]; simp [e0]; grind
  have hs4_1H : sumPow4 (H16 e0) = (1 : K) / 16 := by
    clear hH hform; unfold sumPow4; rw [finSum_congr (fun i => by rw [H16_e0_eval i]), finSum_const, natK_16]; grind
  have hs6_1 : sumPow6 e0 = 1 := by clear hH hform; unfold sumPow6; rw [finSum_16]; simp [e0]; grind
  have hs6_1H : sumPow6 (H16 e0) = (1 : K) / 256 := by
    clear hH hform; unfold sumPow6; rw [finSum_congr (fun i => by rw [H16_e0_eval i]), finSum_const, natK_16]; grind
  have hn2 : normSq e01 = 2 := by clear hH hform; unfold normSq; rw [finSum_16]; simp [e01]; grind
  have hn2H : normSq (H16 e01) = 2 := by
    clear hH hform; unfold normSq
    have hpow : ∀ i : Fin 16, (H16 e01 i) ^ 2 = if (i.val &&& 1) == 1 then (0 : K) else ((1 : K) / 2) ^ 2 := by
      intro i; rw [H16_e01_eval i]; cases ((i.val &&& 1) == 1) <;> simp <;> grind
    rw [finSum_congr hpow, finSum_16_even_mask]; grind
  have hs4_2 : sumPow4 e01 = 2 := by clear hH hform; unfold sumPow4; rw [finSum_16]; simp [e01]; grind
  have hs4_2H : sumPow4 (H16 e01) = (1 : K) / 2 := by
    clear hH hform; unfold sumPow4
    have hpow : ∀ i : Fin 16, (H16 e01 i) ^ 4 = if (i.val &&& 1) == 1 then (0 : K) else ((1 : K) / 2) ^ 4 := by
      intro i; rw [H16_e01_eval i]; cases ((i.val &&& 1) == 1) <;> simp <;> grind
    rw [finSum_congr hpow, finSum_16_even_mask]; grind
  have hs6_2 : sumPow6 e01 = 2 := by clear hH hform; unfold sumPow6; rw [finSum_16]; simp [e01]; grind
  have hs6_2H : sumPow6 (H16 e01) = (1 : K) / 8 := sumPow6_H16_e01
  rw [hn1, hn1H, hs4_1, hs4_1H, hs6_1, hs6_1H] at heq1
  rw [hn2, hn2H, hs4_2, hs4_2H, hs6_2, hs6_2H] at heq2
  clear hH hform
  have hb3 : b3 = 0 := eq_zero_of_mul_nat_eq_zero 7 (by omega) (by grind)
  have hb2 : b2 = 0 := eq_zero_of_mul_nat_eq_zero 8 (by omega) (by grind)
  refine ⟨15 * C, fun u => ?_⟩
  rw [moment6_of_even_trans (by omega) T6 hs he ht u]
  change 15 * C * (normSq u) ^ 3 + b2 * (normSq u) * (sumPow4 u) + b3 * (sumPow6 u) = 15 * C * (normSq u) ^ 3
  rw [hb2, hb3]; grind

/-- Theorem 1.4c (`BW_{16}` Degree-6 Isotropy Directly from `RM(2,4)` Sign-Flip Invariance):
    Derives `EvenMult6` from `InRM2` sign-flip invariance (`rm2_sign_flips_preserve_BW16`) rather than assuming it! -/
theorem bw16_spherical_7_design_isotropy_deg6_from_rm2
    (T6 : Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hs : Sym6 T6)
    (hsign : ∀ s : Fin 16 → Bool, InRM2 s →
      ∀ i1 i2 i3 i4 i5 i6,
        signVal (K := K) (s i1) * signVal (s i2) * signVal (s i3) *
        signVal (s i4) * signVal (s i5) * signVal (s i6) *
        T6 i1 i2 i3 i4 i5 i6 = T6 i1 i2 i3 i4 i5 i6)
    (ht : Trans3On6 T6)
    (hH : ∀ u : Fin 16 → K, moment6 T6 (H16 u) = moment6 T6 u) :
    ∃ c6 : K, ∀ u : Fin 16 → K, moment6 T6 u = c6 * (normSq u) ^ 3 :=
  bw16_spherical_7_design_isotropy_deg6 T6 hs (rm2_sign_flips_kill_odd_mult6_bw16 T6 hsign) ht hH

/-! #### Part 2C: Closing ALL Remaining `BW_16` Group-Action Hypotheses (`EvenMult4` & `GA(4,2)` 3-Transitivity) -/

/-- Exact integer finite-sum invariance under ANY bijection `f, g : Fin d → Fin d`. -/
theorem finSum_int_bij {d : Nat} (f g : Fin d → Fin d)
    (hfg : ∀ x, f (g x) = x) (hgf : ∀ x, g (f x) = x) (w : Fin d → Int) :
    finSum (fun i : Fin d => w (f i)) = finSum w := by
  have h1 : ∀ i : Fin d, w (f i) = finSum (fun j : Fin d => if j = f i then w j else 0) :=
    fun i => (finSum_int_ite_eq (f i) w).symm
  rw [finSum_int_congr h1, finSum_int_swap]
  apply finSum_int_congr; intro j
  have h2 : ∀ i : Fin d, (if j = f i then w j else 0) = (if i = g j then w j else 0) := by
    intro i; by_cases hi : i = g j
    · subst hi; rw [hfg j]; simp
    · have hne : j ≠ f i := by intro h; apply hi; rw [h, hgf i]
      simp [hi, hne]
  rw [finSum_int_congr h2, finSum_int_ite_eq (g j) (fun _ => w j)]

private theorem exists_odd_of_not_paired4 {d : Nat} (i j k l : Fin d)
    (h : ¬ ((i = j ∧ k = l) ∨ (i = k ∧ j = l) ∨ (i = l ∧ j = k))) :
    ∃ a : Fin d, ((if i = a then 1 else 0) + (if j = a then 1 else 0) +
                  (if k = a then 1 else 0) + (if l = a then 1 else 0)) % 2 = 1 := by
  by_cases hij : i = j
  · subst hij; refine ⟨k, ?_⟩
    have hlk : l ≠ k := fun e => h (Or.inl ⟨rfl, e.symm⟩)
    by_cases hik : i = k <;> by_cases hil : i = l <;> simp_all
  · by_cases hik : i = k
    · subst hik; refine ⟨j, ?_⟩
      have hlj : l ≠ j := fun e => h (Or.inr (Or.inl ⟨rfl, e.symm⟩))
      by_cases hil : i = l <;> simp_all
    · by_cases hil : i = l
      · subst hil; refine ⟨j, ?_⟩
        have hkj : k ≠ j := fun e => h (Or.inr (Or.inr ⟨rfl, e.symm⟩))
        simp_all
      · refine ⟨i, ?_⟩
        have hji : j ≠ i := Ne.symm hij
        have hki : k ≠ i := Ne.symm hik
        have hli : l ≠ i := Ne.symm hil
        simp [hji, hki, hli]

/-- `RM(2, 4)` sign-flip invariance derives `EvenMult4` for `BW_16` degree-4 tensors! -/
theorem rm2_sign_flips_kill_odd_mult4_bw16
    (T : Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hsign : ∀ s : Fin 16 → Bool, InRM2 s →
      ∀ i1 i2 i3 i4,
        signVal (K := K) (s i1) * signVal (s i2) * signVal (s i3) * signVal (s i4) *
        T i1 i2 i3 i4 = T i1 i2 i3 i4) :
    EvenMult4 T := by
  intro i1 i2 i3 i4 hnot
  rcases exists_odd_of_not_paired4 i1 i2 i3 i4 hnot with ⟨a, hodd⟩
  have hlt_d0 : (a.val ^^^ 1) < 16 := by
    have h : ∀ p : Fin 16, (p.val ^^^ 1) < 16 := by decide
    exact h a
  let d0 : Fin 16 := ⟨a.val ^^^ 1, hlt_d0⟩
  have hd0 : d0 ≠ a := by
    have : ∀ p : Fin 16, (p.val ^^^ 1) ≠ p.val := by decide
    intro h; exact this a (congrArg Fin.val h)
  let pick (x : Fin 16) : Fin 16 := if x = a then d0 else x
  have hpick_ne : ∀ x : Fin 16, pick x ≠ a := by
    intro x; dsimp only [pick]; by_cases h : x = a <;> simp [h, hd0]
  rcases exists_disjoint_2flat_fin16 a (pick i1) (pick i2) (pick i3) (pick i4) d0
      (hpick_ne i1) (hpick_ne i2) (hpick_ne i3) (hpick_ne i4) hd0 with
    ⟨u, v, hu, hv, huv, ha, hj1, hj2, hj3, hj4, _⟩
  have eval_one : ∀ x : Fin 16, twoFlatRM2 a u v (pick x) = false →
      twoFlatRM2 a u v x = decide (x = a) := by
    intro x hpx
    by_cases hxa : x = a
    · subst hxa; simp [ha]
    · have hp : pick x = x := by dsimp only [pick]; simp [hxa]
      rw [hp] at hpx; simp [hxa, hpx]
  have hs1 := eval_one i1 hj1
  have hs2 := eval_one i2 hj2
  have hs3 := eval_one i3 hj3
  have hs4 := eval_one i4 hj4
  have hinv := hsign (twoFlatRM2 a u v) (twoFlatRM2_in_RM2 a u v hu hv huv) i1 i2 i3 i4
  rw [hs1, hs2, hs3, hs4] at hinv
  repeat rw [signVal_xor] at hinv
  have hxor_true :
      xor (xor (xor (decide (i1 = a)) (decide (i2 = a))) (decide (i3 = a))) (decide (i4 = a)) = true := by
    by_cases c1 : i1 = a <;> by_cases c2 : i2 = a <;> by_cases c3 : i3 = a <;> by_cases c4 : i4 = a <;> simp_all
  rw [hxor_true] at hinv
  simp only [signVal, ↓reduceIte] at hinv
  exact signVal_mul_neg hinv

/-- Elementary generators of `GA(4, 2)` on `F_2^4 ≅ Fin 16`: translations `x ↦ x ⊕ t` and bit-shears. -/
def gaTrans (t x : Fin 16) : Fin 16 := ⟨x.val ^^^ t.val, nat_xor_lt16 x.isLt t.isLt⟩

private theorem gaShear_lt16 (p q : Fin 4) (x : Fin 16) :
    (x.val ^^^ (if ((x.val >>> q.val) &&& 1) == 1 then (1 <<< p.val) else 0)) < 16 := by
  revert p q x; decide

def gaShear (p q : Fin 4) (x : Fin 16) : Fin 16 :=
  ⟨x.val ^^^ (if ((x.val >>> q.val) &&& 1) == 1 then (1 <<< p.val) else 0), gaShear_lt16 p q x⟩

inductive GA42Gen where
  | trans (t : Fin 16)
  | shear (p q : Fin 4) (hpq : p ≠ q)
  deriving DecidableEq

def ga42GenApply : GA42Gen → Fin 16 → Fin 16
  | .trans t, x => gaTrans t x
  | .shear p q _, x => gaShear p q x

def ga42Apply : List GA42Gen → Fin 16 → Fin 16
  | [], x => x
  | g :: gs, x => ga42Apply gs (ga42GenApply g x)

private theorem gaTrans_invol (t x : Fin 16) : gaTrans t (gaTrans t x) = x := by
  revert t x; decide

private theorem gaShear_invol (p q : Fin 4) (hpq : p ≠ q) (x : Fin 16) :
    gaShear p q (gaShear p q x) = x := by
  revert p q x hpq; decide

theorem ga42GenApply_invol (g : GA42Gen) (x : Fin 16) :
    ga42GenApply g (ga42GenApply g x) = x := by
  cases g with
  | trans t => exact gaTrans_invol t x
  | shear p q hpq => exact gaShear_invol p q hpq x

theorem ga42Apply_append (ws1 ws2 : List GA42Gen) (x : Fin 16) :
    ga42Apply (ws1 ++ ws2) x = ga42Apply ws2 (ga42Apply ws1 x) := by
  induction ws1 generalizing x with
  | nil => rfl
  | cons g gs ih => simp only [List.cons_append, ga42Apply, ih]

theorem ga42Apply_reverse_cancel (ws : List GA42Gen) (x : Fin 16) :
    ga42Apply ws.reverse (ga42Apply ws x) = x := by
  induction ws generalizing x with
  | nil => rfl
  | cons g gs ih =>
    simp only [List.reverse_cons, ga42Apply, ga42Apply_append, ih, ga42GenApply_invol]

private theorem popParity4_gaShear (p q : Fin 4) (hpq : p ≠ q) (m x : Fin 16) :
    popParity4 (m.val &&& (gaShear p q x).val) = popParity4 ((gaShear q p m).val &&& x.val) := by
  revert p q m x hpq; decide

private theorem fin16_bits_mask (m : Fin 16) :
    (if ((m.val &&& 1) == 1) then 1 else 0) +
    (if (((m.val >>> 1) &&& 1) == 1) then 2 else 0) +
    (if (((m.val >>> 2) &&& 1) == 1) then 4 else 0) +
    (if (((m.val >>> 3) &&& 1) == 1) then 8 else 0) = m.val := by
  revert m; decide

theorem gaTrans_preserves_BW16 (t : Fin 16) (w : Fin 16 → Int) (hw : InSqrt2BW16 w) :
    InSqrt2BW16 (fun i => w (gaTrans t i)) := by
  rcases hw with ⟨⟨b0, a0, a1, a2, a3, hrm⟩, hsum4⟩
  let m : Fin 16 := ⟨(if a0 then 1 else 0) + (if a1 then 2 else 0) + (if a2 then 4 else 0) + (if a3 then 8 else 0),
    by cases a0 <;> cases a1 <;> cases a2 <;> cases a3 <;> decide⟩
  constructor
  · refine ⟨xor b0 (popParity4 (m.val &&& t.val)), a0, a1, a2, a3, fun i => ?_⟩
    rw [hrm (gaTrans t i), rm1Eval_eq_pop, rm1Eval_eq_pop]
    have hp : popParity4 (m.val &&& (gaTrans t i).val) =
        xor (popParity4 (m.val &&& i.val)) (popParity4 (m.val &&& t.val)) :=
      (popParity4_xor_and m i t).symm
    change (if xor b0 (popParity4 (m.val &&& (gaTrans t i).val)) then (1 : Int) else 0) =
           (if xor (xor b0 (popParity4 (m.val &&& t.val))) (popParity4 (m.val &&& i.val)) then 1 else 0)
    rw [hp]
    cases b0 <;> cases popParity4 (m.val &&& i.val) <;> cases popParity4 (m.val &&& t.val) <;> rfl
  · rw [finSum_int_bij (gaTrans t) (gaTrans t) (gaTrans_invol t) (gaTrans_invol t) w]
    exact hsum4

theorem gaShear_preserves_BW16 (p q : Fin 4) (hpq : p ≠ q) (w : Fin 16 → Int) (hw : InSqrt2BW16 w) :
    InSqrt2BW16 (fun i => w (gaShear p q i)) := by
  rcases hw with ⟨⟨b0, a0, a1, a2, a3, hrm⟩, hsum4⟩
  let m : Fin 16 := ⟨(if a0 then 1 else 0) + (if a1 then 2 else 0) + (if a2 then 4 else 0) + (if a3 then 8 else 0),
    by cases a0 <;> cases a1 <;> cases a2 <;> cases a3 <;> decide⟩
  let m' : Fin 16 := gaShear q p m
  constructor
  · refine ⟨b0, (m'.val &&& 1) == 1, ((m'.val >>> 1) &&& 1) == 1,
                ((m'.val >>> 2) &&& 1) == 1, ((m'.val >>> 3) &&& 1) == 1, fun i => ?_⟩
    rw [hrm (gaShear p q i), rm1Eval_eq_pop, rm1Eval_eq_pop, fin16_bits_mask m']
    have hp := popParity4_gaShear p q hpq m i
    change (if xor b0 (popParity4 (m.val &&& (gaShear p q i).val)) then (1 : Int) else 0) =
           (if xor b0 (popParity4 (m'.val &&& i.val)) then 1 else 0)
    rw [hp]
  · rw [finSum_int_bij (gaShear p q) (gaShear p q) (gaShear_invol p q hpq) (gaShear_invol p q hpq) w]
    exact hsum4

/-- Every element of `GA(4, 2)` preserves `sqrt(2) * BW_16` (`InSqrt2BW16`)! -/
theorem ga42_preserves_BW16 (ws : List GA42Gen) (w : Fin 16 → Int) (hw : InSqrt2BW16 w) :
    InSqrt2BW16 (fun i => w (ga42Apply ws i)) := by
  induction ws generalizing w with
  | nil => exact hw
  | cons g gs ih =>
    have hstep : InSqrt2BW16 (fun i => w (ga42Apply gs i)) := ih w hw
    cases g with
    | trans t => exact gaTrans_preserves_BW16 t (fun i => w (ga42Apply gs i)) hstep
    | shear p q hpq => exact gaShear_preserves_BW16 p q hpq (fun i => w (ga42Apply gs i)) hstep

private def bitIs1 (x : Fin 16) (k : Fin 4) : Bool := ((x.val >>> k.val) &&& 1) == 1

/-- Constructive `GL(4, 2)` Gaussian-elimination word (<= 8 shears) mapping `(0, u, v) ↦ (0, 1, 2)`. -/
def gl42Send12 (u v : Fin 16) : List GA42Gen :=
  let g1 : List GA42Gen :=
    if bitIs1 u 0 then []
    else if bitIs1 u 1 then [.shear 0 1 (by decide)]
    else if bitIs1 u 2 then [.shear 0 2 (by decide)]
    else [.shear 0 3 (by decide)]
  let u1 := ga42Apply g1 u
  let v1 := ga42Apply g1 v
  let g2 : List GA42Gen :=
    (if bitIs1 u1 1 then [.shear 1 0 (by decide)] else []) ++
    (if bitIs1 u1 2 then [.shear 2 0 (by decide)] else []) ++
    (if bitIs1 u1 3 then [.shear 3 0 (by decide)] else [])
  let v2 := ga42Apply g2 v1
  let g3 : List GA42Gen :=
    if bitIs1 v2 1 then []
    else if bitIs1 v2 2 then [.shear 1 2 (by decide)]
    else [.shear 1 3 (by decide)]
  let v3 := ga42Apply g3 v2
  let g4 : List GA42Gen :=
    (if bitIs1 v3 0 then [.shear 0 1 (by decide)] else []) ++
    (if bitIs1 v3 2 then [.shear 2 1 (by decide)] else []) ++
    (if bitIs1 v3 3 then [.shear 3 1 (by decide)] else [])
  g1 ++ g2 ++ g3 ++ g4

private theorem gl42Send12_spec (u v : Fin 16) (hu : u ≠ 0) (hv : v ≠ 0) (huv : u ≠ v) :
    ga42Apply (gl42Send12 u v) 0 = 0 ∧
    ga42Apply (gl42Send12 u v) u = 1 ∧
    ga42Apply (gl42Send12 u v) v = 2 := by
  revert u v hu hv huv; decide

/-- Constructive 3-transitivity of `GA(4, 2)` on `Fin 16`: maps `(0, 1, 2)` to ANY distinct `(i, j, k)`! -/
theorem ga42_is_3_transitive (i j k : Fin 16) (hij : i ≠ j) (hik : i ≠ k) (hjk : j ≠ k) :
    ∃ ws : List GA42Gen, ga42Apply ws 0 = i ∧ ga42Apply ws 1 = j ∧ ga42Apply ws 2 = k := by
  let u := gaTrans i j
  let v := gaTrans i k
  have hu : u ≠ 0 := by
    intro h; apply hij; have := congrArg (gaTrans i) h
    rw [gaTrans_invol] at this; have h0 : gaTrans i 0 = i := by
      unfold gaTrans; apply Fin.ext; simp
    rw [h0] at this; exact this.symm
  have hv : v ≠ 0 := by
    intro h; apply hik; have := congrArg (gaTrans i) h
    rw [gaTrans_invol] at this; have h0 : gaTrans i 0 = i := by
      unfold gaTrans; apply Fin.ext; simp
    rw [h0] at this; exact this.symm
  have huv : u ≠ v := by
    intro h; apply hjk; have := congrArg (gaTrans i) h
    rw [gaTrans_invol, gaTrans_invol] at this; exact this
  have hspec := gl42Send12_spec u v hu hv huv
  let fwd : List GA42Gen := GA42Gen.trans i :: gl42Send12 u v
  refine ⟨fwd.reverse, ?_, ?_, ?_⟩
  · have h0 : ga42Apply fwd i = 0 := by
      simp only [fwd, ga42Apply, ga42GenApply]
      have hself : gaTrans i i = 0 := by unfold gaTrans; apply Fin.ext; simp [Nat.xor_self]
      rw [hself]; exact hspec.1
    rw [← h0, ga42Apply_reverse_cancel]
  · have h1 : ga42Apply fwd j = 1 := by
      simp only [fwd, ga42Apply, ga42GenApply]; exact hspec.2.1
    rw [← h1, ga42Apply_reverse_cancel]
  · have h2 : ga42Apply fwd k = 2 := by
      simp only [fwd, ga42Apply, ga42GenApply]; exact hspec.2.2
    rw [← h2, ga42Apply_reverse_cancel]

private theorem exists_third_fin16 (i j : Fin 16) : ∃ k : Fin 16, i ≠ k ∧ j ≠ k := by
  by_cases h0 : i ≠ 0 ∧ j ≠ 0
  · exact ⟨0, h0⟩
  by_cases h1 : i ≠ 1 ∧ j ≠ 1
  · exact ⟨1, h1⟩
  by_cases h2 : i ≠ 2 ∧ j ≠ 2
  · exact ⟨2, h2⟩
  exfalso; have := i.isLt; have := j.isLt
  have c0 : i = 0 ∨ j = 0 := by by_cases a : i = 0; exact Or.inl a; by_cases b : j = 0; exact Or.inr b; exact False.elim (h0 ⟨a, b⟩)
  have c1 : i = 1 ∨ j = 1 := by by_cases a : i = 1; exact Or.inl a; by_cases b : j = 1; exact Or.inr b; exact False.elim (h1 ⟨a, b⟩)
  have c2 : i = 2 ∨ j = 2 := by by_cases a : i = 2; exact Or.inl a; by_cases b : j = 2; exact Or.inr b; exact False.elim (h2 ⟨a, b⟩)
  rcases c0 with rfl | rfl <;> rcases c1 with h | h <;> rcases c2 with h' | h' <;> simp_all

omit [Field K] [IsCharP K 0] in
/-- `GA(4, 2)` permutation invariance derives `Trans2On4` directly! -/
theorem ga42_inv_implies_trans2_bw16
    (T4 : Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hga : ∀ ws : List GA42Gen, ∀ i1 i2 i3 i4 : Fin 16,
      T4 (ga42Apply ws i1) (ga42Apply ws i2) (ga42Apply ws i3) (ga42Apply ws i4) = T4 i1 i2 i3 i4) :
    Trans2On4 T4 := by
  constructor
  · intro i j
    have hi : T4 i i i i = T4 0 0 0 0 := by
      have h0 : ga42Apply [.trans i] 0 = i := by simp [ga42Apply, ga42GenApply, gaTrans]
      have := hga [.trans i] 0 0 0 0; rw [h0] at this; exact this
    have hj : T4 j j j j = T4 0 0 0 0 := by
      have h0 : ga42Apply [.trans j] 0 = j := by simp [ga42Apply, ga42GenApply, gaTrans]
      have := hga [.trans j] 0 0 0 0; rw [h0] at this; exact this
    rw [hi, hj]
  · intro i j i' j' hij hij'
    rcases exists_third_fin16 i j with ⟨k, hik, hjk⟩
    rcases exists_third_fin16 i' j' with ⟨k', hik', hjk'⟩
    rcases ga42_is_3_transitive i j k hij hik hjk with ⟨ws, h0, h1, _⟩
    rcases ga42_is_3_transitive i' j' k' hij' hik' hjk' with ⟨ws', h0', h1', _⟩
    have a1 := hga ws 0 0 1 1; rw [h0, h1] at a1
    have a2 := hga ws' 0 0 1 1; rw [h0', h1'] at a2
    rw [a1, a2]

omit [Field K] [IsCharP K 0] in
/-- `GA(4, 2)` permutation invariance derives `Trans3On6` directly! -/
theorem ga42_inv_implies_trans3_bw16
    (T6 : Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hga : ∀ ws : List GA42Gen, ∀ i1 i2 i3 i4 i5 i6 : Fin 16,
      T6 (ga42Apply ws i1) (ga42Apply ws i2) (ga42Apply ws i3)
         (ga42Apply ws i4) (ga42Apply ws i5) (ga42Apply ws i6) = T6 i1 i2 i3 i4 i5 i6) :
    Trans3On6 T6 := by
  refine ⟨?_, ?_, ?_⟩
  · intro i j
    have hi : T6 i i i i i i = T6 0 0 0 0 0 0 := by
      have h0 : ga42Apply [.trans i] 0 = i := by simp [ga42Apply, ga42GenApply, gaTrans]
      have := hga [.trans i] 0 0 0 0 0 0; rw [h0] at this; exact this
    have hj : T6 j j j j j j = T6 0 0 0 0 0 0 := by
      have h0 : ga42Apply [.trans j] 0 = j := by simp [ga42Apply, ga42GenApply, gaTrans]
      have := hga [.trans j] 0 0 0 0 0 0; rw [h0] at this; exact this
    rw [hi, hj]
  · intro i j i' j' hij hij'
    rcases exists_third_fin16 i j with ⟨k, hik, hjk⟩
    rcases exists_third_fin16 i' j' with ⟨k', hik', hjk'⟩
    rcases ga42_is_3_transitive i j k hij hik hjk with ⟨ws, h0, h1, _⟩
    rcases ga42_is_3_transitive i' j' k' hij' hik' hjk' with ⟨ws', h0', h1', _⟩
    have a1 := hga ws 0 0 0 0 1 1; rw [h0, h1] at a1
    have a2 := hga ws' 0 0 0 0 1 1; rw [h0', h1'] at a2
    rw [a1, a2]
  · intro i j k i' j' k' hij hik hjk hij' hik' hjk'
    rcases ga42_is_3_transitive i j k hij hik hjk with ⟨ws, h0, h1, h2⟩
    rcases ga42_is_3_transitive i' j' k' hij' hik' hjk' with ⟨ws', h0', h1', h2'⟩
    have a1 := hga ws 0 0 1 1 2 2; rw [h0, h1, h2] at a1
    have a2 := hga ws' 0 0 1 1 2 2; rw [h0', h1', h2'] at a2
    rw [a1, a2]

/-- Theorem 1.4d (`BW_{16}` Degree-4 Isotropy SOLELY from `Aut(BW_16)` Generators: `RM(2,4)`, `GA(4,2)`, `H16`)! -/
theorem bw16_spherical_7_design_isotropy_deg4_from_aut
    (T4 : Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hs : Sym4 T4)
    (hsign : ∀ s : Fin 16 → Bool, InRM2 s →
      ∀ i1 i2 i3 i4,
        signVal (K := K) (s i1) * signVal (s i2) * signVal (s i3) * signVal (s i4) *
        T4 i1 i2 i3 i4 = T4 i1 i2 i3 i4)
    (hga : ∀ ws : List GA42Gen, ∀ i1 i2 i3 i4 : Fin 16,
      T4 (ga42Apply ws i1) (ga42Apply ws i2) (ga42Apply ws i3) (ga42Apply ws i4) = T4 i1 i2 i3 i4)
    (hH : ∀ u : Fin 16 → K, moment4 T4 (H16 u) = moment4 T4 u) :
    ∃ c4 : K, ∀ u : Fin 16 → K, moment4 T4 u = c4 * (normSq u) ^ 2 :=
  bw16_spherical_7_design_isotropy_deg4 T4 hs
    (rm2_sign_flips_kill_odd_mult4_bw16 T4 hsign)
    (ga42_inv_implies_trans2_bw16 T4 hga) hH

/-- Theorem 1.4e (`BW_{16}` Degree-6 Isotropy SOLELY from `Aut(BW_16)` Generators: `RM(2,4)`, `GA(4,2)`, `H16`)! -/
theorem bw16_spherical_7_design_isotropy_deg6_from_aut
    (T6 : Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → Fin 16 → K)
    (hs : Sym6 T6)
    (hsign : ∀ s : Fin 16 → Bool, InRM2 s →
      ∀ i1 i2 i3 i4 i5 i6,
        signVal (K := K) (s i1) * signVal (s i2) * signVal (s i3) *
        signVal (s i4) * signVal (s i5) * signVal (s i6) *
        T6 i1 i2 i3 i4 i5 i6 = T6 i1 i2 i3 i4 i5 i6)
    (hga : ∀ ws : List GA42Gen, ∀ i1 i2 i3 i4 i5 i6 : Fin 16,
      T6 (ga42Apply ws i1) (ga42Apply ws i2) (ga42Apply ws i3)
         (ga42Apply ws i4) (ga42Apply ws i5) (ga42Apply ws i6) = T6 i1 i2 i3 i4 i5 i6)
    (hH : ∀ u : Fin 16 → K, moment6 T6 (H16 u) = moment6 T6 u) :
    ∃ c6 : K, ∀ u : Fin 16 → K, moment6 T6 u = c6 * (normSq u) ^ 3 :=
  bw16_spherical_7_design_isotropy_deg6 T6 hs
    (rm2_sign_flips_kill_odd_mult6_bw16 T6 hsign)
    (ga42_inv_implies_trans3_bw16 T6 hga) hH

end ConcreteLattices

/-! ### Part 3: Exact USQ (`Z^d`) L^2-Trap, L^4/L^6 Anisotropy Separation & E_8 Rational Certificates -/

section USQSeparation
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

/-- Exact closed-form directional L^2, L^4, L^6 moments of `Unif([-1/2, 1/2]^d)` (`USQ` / `Z^d`). -/
def usqM2 {d : Nat} (u : Fin d → K) : K := normSq u / 12
def usqM4 {d : Nat} (u : Fin d → K) : K := (normSq u) ^ 2 / 48 - sumPow4 u / 120
def usqM6 {d : Nat} (u : Fin d → K) : K :=
  5 * (normSq u) ^ 3 / 576 - normSq u * sumPow4 u / 96 + sumPow6 u / 252

/-- Theorem 2.1 (The L^2 Isotropy Trap): `USQ` (`Z^d`) is ALREADY strictly `O(d)`-isotropic at `2m = 2`! -/
theorem usq_m2_isotropic_trap {K : Type} [Field K] {d : Nat} (u v : Fin d → K)
    (hu : normSq u = 1) (hv : normSq v = 1) :
    usqM2 u = usqM2 v ∧ usqM2 u = 1 / 12 := by
  unfold usqM2; rw [hu, hv]; exact ⟨rfl, rfl⟩

/-- Theorem 2.2 (Exact `USQ` `L^4` Anisotropy Envelope):
    For ALL `d ≥ 1` and ALL unit vectors `u ∈ S^{d-1}`,
      `1/80 ≤ M_4(Z^d; u) ≤ (5*d - 2) / (240*d)` (exact ratio `(5*d - 2) / (3*d)`). -/
theorem usq_m4_exact_bounds {d : Nat} (hd : 0 < d) (u : Fin d → K) (hu : normSq u = 1) :
    (1 : K) / 80 ≤ usqM4 u ∧ usqM4 u ≤ (5 * natK d - 2) / (240 * natK d) := by
  unfold usqM4
  rw [hu]
  have hup4 : sumPow4 u ≤ 1 := by
    have := sumPow4_le_normSq_sq u; rw [hu] at this; grind
  have hcs : (1 : K) ≤ natK d * sumPow4 u := by
    have := finSum_sq_le_card_mul_sum_sq (fun i : Fin d => (u i) ^ 2)
    have hpow : finSum (fun i : Fin d => ((u i) ^ 2) ^ 2) = sumPow4 u := by
      unfold sumPow4; apply finSum_congr; intro i; grind
    rw [hpow] at this
    change (normSq u) ^ 2 ≤ natK d * sumPow4 u at this
    rw [hu] at this; grind
  have hd_pos : (0 : K) < natK d := by
    have h1 : (0 : K) < 1 := OrderedRing.zero_lt_one
    clear hup4 hcs hu u
    induction d with
    | zero => omega
    | succ k ih =>
      rw [natK_succ]
      by_cases hk : k = 0
      · subst hk; rw [natK_zero]; grind
      · have hkp := ih (by omega); grind
  have h120_pos : (0 : K) < 120 := by
    have h1 : (0 : K) < 1 := OrderedRing.zero_lt_one; grind
  have h120d_pos : (0 : K) < 120 * natK d := by
    have := OrderedRing.mul_lt_mul_of_pos_right h120_pos hd_pos; grind
  have hd_ne : natK (K := K) d ≠ 0 := by
    intro h0; rw [h0] at hd_pos
    exact ((Std.LawfulOrderLT.lt_iff (0 : K) 0).mp hd_pos).2 (Std.IsPreorder.le_refl 0)
  have h120_ne : (120 : K) ≠ 0 := by
    intro h0; rw [h0] at h120_pos
    exact ((Std.LawfulOrderLT.lt_iff (0 : K) 0).mp h120_pos).2 (Std.IsPreorder.le_refl 0)
  have h120d_ne : (120 * natK (K := K) d) ≠ 0 := by
    intro h0; rw [h0] at h120d_pos
    exact ((Std.LawfulOrderLT.lt_iff (0 : K) 0).mp h120d_pos).2 (Std.IsPreorder.le_refl 0)
  constructor
  · have hdiff : 0 ≤ 1 - sumPow4 u := by
      have := (OrderedAdd.add_le_left_iff (-sumPow4 u)).mp hup4; grind
    have hinv120 := ((Std.LawfulOrderLT.lt_iff 0 (120 : K)⁻¹).mp (pos_inv_of_pos h120_pos)).1
    have hscaled := mul_nonneg_of hdiff hinv120
    have hident : (1 : K) ^ 2 / 48 - sumPow4 u / 120 - 1 / 80 = (1 - sumPow4 u) * (120 : K)⁻¹ := by
      have := Field.inv_mul_cancel h120_ne; grind
    rw [← hident] at hscaled
    have := (OrderedAdd.add_le_left_iff ((1 : K) / 80)).mp hscaled
    grind
  · have hdiff : 0 ≤ natK d * sumPow4 u - 1 := by
      have := (OrderedAdd.add_le_left_iff (-1 : K)).mp hcs; grind
    have hinv := ((Std.LawfulOrderLT.lt_iff 0 (120 * natK (K := K) d)⁻¹).mp (pos_inv_of_pos h120d_pos)).1
    have hscaled := mul_nonneg_of hdiff hinv
    have hident : (5 * natK d - 2) / (240 * natK d) - ((1 : K) ^ 2 / 48 - sumPow4 u / 120) =
        (natK d * sumPow4 u - 1) * (120 * natK d)⁻¹ := by
      have h1 := Field.inv_mul_cancel h120d_ne
      have h2 := Field.inv_mul_cancel hd_ne
      have h3 := Field.inv_mul_cancel h120_ne
      grind
    rw [← hident] at hscaled
    have := (OrderedAdd.add_le_left_iff ((1 : K) ^ 2 / 48 - sumPow4 u / 120)).mp hscaled
    grind

/-- Theorem 2.2b (Exact `USQ` `L^6` Global Anisotropy Envelope on `S^{d-1}` for ALL `d ≥ 1`!):
    Pure sum-of-squares proof (zero calculus / zero KKT):
      `1/448 ≤ M_6(Z^d; u) ≤ 5/576 - 1/(96*d) + 1/(252*d^2)` for ALL `d ≥ 1` and `‖u‖² = 1`! -/
theorem usq_m6_exact_bounds {d : Nat} (hd : 0 < d) (u : Fin d → K) (hu : normSq u = 1) :
    (1 : K) / 448 ≤ usqM6 u ∧
    usqM6 u ≤ (5 : K) / 576 - 1 / (96 * natK d) + 1 / (252 * (natK d) ^ 2) := by
  unfold usqM6
  rw [hu]
  have h1 : (0 : K) < 1 := OrderedRing.zero_lt_one
  have hd_pos : (0 : K) < natK d := by
    clear hu u
    induction d with
    | zero => omega
    | succ k ih =>
      rw [natK_succ]
      by_cases hk : k = 0
      · subst hk; rw [natK_zero]; grind
      · have hkp := ih (by omega); grind
  have hd_ne : natK (K := K) d ≠ 0 := by
    intro h0; rw [h0] at hd_pos
    exact ((Std.LawfulOrderLT.lt_iff (0 : K) 0).mp hd_pos).2 (Std.IsPreorder.le_refl 0)
  have h96_ne : (96 : K) ≠ 0 := by
    have hpos : (0 : K) < 96 := by grind
    intro h0; rw [h0] at hpos
    exact ((Std.LawfulOrderLT.lt_iff (0 : K) 0).mp hpos).2 (Std.IsPreorder.le_refl 0)
  have h252_ne : (252 : K) ≠ 0 := by
    have hpos : (0 : K) < 252 := by grind
    intro h0; rw [h0] at hpos
    exact ((Std.LawfulOrderLT.lt_iff (0 : K) 0).mp hpos).2 (Std.IsPreorder.le_refl 0)
  have h448_ne : (448 : K) ≠ 0 := by
    have hpos : (0 : K) < 448 := by grind
    intro h0; rw [h0] at hpos
    exact ((Std.LawfulOrderLT.lt_iff (0 : K) 0).mp hpos).2 (Std.IsPreorder.le_refl 0)
  have h576_ne : (576 : K) ≠ 0 := by
    have hpos : (0 : K) < 576 := by grind
    intro h0; rw [h0] at hpos
    exact ((Std.LawfulOrderLT.lt_iff (0 : K) 0).mp hpos).2 (Std.IsPreorder.le_refl 0)
  have h2016_pos : (0 : K) < 2016 := by grind
  have h2016_ne : (2016 : K) ≠ 0 := by
    intro h0; rw [h0] at h2016_pos
    exact ((Std.LawfulOrderLT.lt_iff (0 : K) 0).mp h2016_pos).2 (Std.IsPreorder.le_refl 0)
  -- Per-coordinate bounds: 0 ≤ u_i^2 ≤ 1
  have hpi_nonneg : ∀ i : Fin d, (0 : K) ≤ (u i) ^ 2 := fun i => sq_nonneg_of (u i)
  have hpi_le_one : ∀ i : Fin d, (u i) ^ 2 ≤ 1 := by
    intro i
    have hrest : 0 ≤ normSq u - (u i) ^ 2 := by
      have hdecomp : normSq u - (u i) ^ 2 = finSum (fun j : Fin d => if j = i then (0 : K) else (u j) ^ 2) := by
        unfold normSq
        have hsum_split : finSum (fun j : Fin d => (u j) ^ 2) =
            finSum (fun j : Fin d => if j = i then (u j) ^ 2 else 0) +
            finSum (fun j : Fin d => if j = i then 0 else (u j) ^ 2) := by
          rw [← finSum_add]; apply finSum_congr; intro j; by_cases hj : j = i <;> simp [hj] <;> grind
        rw [hsum_split, finSum_ite_eq i (fun j => (u j) ^ 2)]; grind
      rw [hdecomp]
      apply finSum_nonneg; intro j; by_cases hj : j = i
      · simp [hj]
      · simp [hj]; exact sq_nonneg_of (u j)
    rw [hu] at hrest
    have := (OrderedAdd.add_le_left_iff ((u i) ^ 2)).mp hrest; grind
  constructor
  · -- Lower bound: usqM6 u - 1/448 = (1/2016) * ∑_i p_i * (1 - p_i) * (13 - 8*p_i) ≥ 0!
    have hterm : ∀ i : Fin d, (0 : K) ≤ (u i) ^ 2 * (1 - (u i) ^ 2) * (13 - 8 * (u i) ^ 2) := by
      intro i
      have hp0 := hpi_nonneg i
      have hp1 := hpi_le_one i
      have h1mp : 0 ≤ 1 - (u i) ^ 2 := by
        have := (OrderedAdd.add_le_left_iff (-(u i) ^ 2)).mp hp1; grind
      have h8le : 8 * (u i) ^ 2 ≤ 8 := by
        have h8pos : (0 : K) ≤ 8 := by grind
        have := mul_nonneg_of h8pos h1mp
        have hstep : 0 ≤ 8 - 8 * (u i) ^ 2 := by grind
        have := (OrderedAdd.add_le_left_iff (8 * (u i) ^ 2)).mp hstep; grind
      have h13m : 0 ≤ 13 - 8 * (u i) ^ 2 := by
        have h5 : (0 : K) ≤ 5 := by grind
        have hdiff : 0 ≤ 8 - 8 * (u i) ^ 2 := by
          have := (OrderedAdd.add_le_left_iff (-8 * (u i) ^ 2)).mp h8le; grind
        have := add_nonneg_of h5 hdiff; grind
      exact mul_nonneg_of (mul_nonneg_of hp0 h1mp) h13m
    have hsum_nn : 0 ≤ finSum (fun i : Fin d => (u i) ^ 2 * (1 - (u i) ^ 2) * (13 - 8 * (u i) ^ 2)) :=
      finSum_nonneg hterm
    have hexpand : finSum (fun i : Fin d => (u i) ^ 2 * (1 - (u i) ^ 2) * (13 - 8 * (u i) ^ 2)) =
        13 * normSq u - 21 * sumPow4 u + 8 * sumPow6 u := by
      have hf : ∀ i : Fin d, (u i) ^ 2 * (1 - (u i) ^ 2) * (13 - 8 * (u i) ^ 2) =
          13 * (u i) ^ 2 + (-(21 * (u i) ^ 4)) + 8 * (u i) ^ 6 := by intro i; grind
      rw [finSum_congr hf, finSum_add, finSum_add, finSum_const_mul, finSum_const_mul]
      have hneg : finSum (fun i : Fin d => -(21 * (u i) ^ 4)) = -(21 * sumPow4 u) := by
        have : (fun i : Fin d => -(21 * (u i) ^ 4)) = (fun i : Fin d => (-21 : K) * (u i) ^ 4) := by funext i; grind
        rw [this, finSum_const_mul]; unfold sumPow4; grind
      rw [hneg]; unfold normSq sumPow6; grind
    rw [hexpand, hu] at hsum_nn
    have hinv := ((Std.LawfulOrderLT.lt_iff 0 (2016 : K)⁻¹).mp (pos_inv_of_pos h2016_pos)).1
    have hsc := mul_nonneg_of hsum_nn hinv
    have hident : 5 * (1 : K) ^ 3 / 576 - 1 * sumPow4 u / 96 + sumPow6 u / 252 - 1 / 448 =
        (13 * 1 - 21 * sumPow4 u + 8 * sumPow6 u) * (2016 : K)⁻¹ := by
      have := Field.inv_mul_cancel h96_ne
      have := Field.inv_mul_cancel h252_ne
      have := Field.inv_mul_cancel h448_ne
      have := Field.inv_mul_cancel h576_ne
      have := Field.inv_mul_cancel h2016_ne
      grind
    rw [← hident] at hsc
    have := (OrderedAdd.add_le_left_iff ((1 : K) / 448)).mp hsc; grind
  · -- Upper bound: for d = 1 exact equality; for d ≥ 2, SOS identity:
    -- 2016 * (RHS - usqM6 u) = ∑_i (p_i - 1/d)^2 * (21 - 8*p_i - 16/d) ≥ 0 (since 21 - 8 - 8 = 5 > 0)!
    by_cases hd1 : d = 1
    · subst hd1
      have hn1 : normSq u = (u 0) ^ 2 := by unfold normSq; simp [finSum]; grind
      have h0sq : (u 0) ^ 2 = 1 := by rw [← hn1, hu]
      have hs4 : sumPow4 u = 1 := by unfold sumPow4; simp [finSum]; grind
      have hs6 : sumPow6 u = 1 := by unfold sumPow6; simp [finSum]; grind
      have hk1 : natK (K := K) 1 = 1 := by rw [natK_succ, natK_zero]; grind
      rw [hs4, hs6, hk1]
      have heq : 5 * (1 : K) ^ 3 / 576 - 1 * 1 / 96 + 1 / 252 = 5 / 576 - 1 / (96 * 1) + 1 / (252 * 1 ^ 2) := by
        have := Field.inv_mul_cancel h96_ne
        have := Field.inv_mul_cancel h252_ne
        have := Field.inv_mul_cancel h576_ne
        grind
      rw [heq]; exact Std.IsPreorder.le_refl _
    · have hd_ge2 : (2 : K) ≤ natK d := by
        have hd2 : 2 ≤ d := by omega
        clear hu u hpi_nonneg hpi_le_one hd_pos hd_ne hd1
        induction d with
        | zero => omega
        | succ k ih =>
          rw [natK_succ]
          by_cases hk : k = 1
          · subst hk; rw [natK_succ, natK_zero]; grind
          · have h2k : (2 : K) ≤ natK k := ih (by omega) (by omega)
            have hle1 : (0 : K) ≤ 1 := ((Std.LawfulOrderLT.lt_iff (0 : K) 1).mp h1).1
            have ha : (2 : K) + 1 ≤ natK k + 1 := (OrderedAdd.add_le_left_iff (1 : K)).mp h2k
            have hb : (2 : K) ≤ 2 + 1 := by
              have := (OrderedAdd.add_le_left_iff (2 : K)).mp hle1; grind
            exact Std.IsPreorder.le_trans (2 : K) (2 + 1) (natK k + 1) hb ha
      let invd : K := (natK d)⁻¹
      have hinvd_mul : invd * natK d = 1 := Field.inv_mul_cancel hd_ne
      have h16d_le8 : 16 * invd ≤ 8 := by
        have hdiff : (0 : K) ≤ natK d - 2 := by
          have := (OrderedAdd.add_le_left_iff (-2 : K)).mp hd_ge2; grind
        have hinv_nn := ((Std.LawfulOrderLT.lt_iff (0 : K) invd).mp (pos_inv_of_pos hd_pos)).1
        have h8nn : (0 : K) ≤ 8 := by grind
        have hsc := mul_nonneg_of h8nn (mul_nonneg_of hdiff hinv_nn)
        have hstep : (0 : K) ≤ 8 - 16 * invd := by grind
        have := (OrderedAdd.add_le_left_iff (16 * invd)).mp hstep; grind
      have hterm : ∀ i : Fin d, (0 : K) ≤ ((u i) ^ 2 - invd) ^ 2 * (21 - 8 * (u i) ^ 2 - 16 * invd) := by
        intro i
        have hsq := sq_nonneg_of ((u i) ^ 2 - invd)
        have hp1 := hpi_le_one i
        have h1mp : (0 : K) ≤ 1 - (u i) ^ 2 := by
          have := (OrderedAdd.add_le_left_iff (-(u i) ^ 2)).mp hp1; grind
        have h8nn : (0 : K) ≤ 8 := by grind
        have h8m : (0 : K) ≤ 8 - 8 * (u i) ^ 2 := by
          have := mul_nonneg_of h8nn h1mp; grind
        have h16m : (0 : K) ≤ 8 - 16 * invd := by
          have := (OrderedAdd.add_le_left_iff (-16 * invd)).mp h16d_le8; grind
        have h5nn : (0 : K) ≤ 5 := by grind
        have hfac : (0 : K) ≤ 21 - 8 * (u i) ^ 2 - 16 * invd := by
          have := add_nonneg_of h5nn (add_nonneg_of h8m h16m); grind
        exact mul_nonneg_of hsq hfac
      have hsum_nn := finSum_nonneg hterm
      have hexpand : finSum (fun i : Fin d => ((u i) ^ 2 - invd) ^ 2 * (21 - 8 * (u i) ^ 2 - 16 * invd)) =
          21 * (sumPow4 u - invd) - 8 * (sumPow6 u - invd ^ 2) := by
        have hf : ∀ i : Fin d,
            ((u i) ^ 2 - invd) ^ 2 * (21 - 8 * (u i) ^ 2 - 16 * invd) =
            (-8 : K) * (u i) ^ 6 + 21 * (u i) ^ 4 + (-42 * invd) * (u i) ^ 2 + (24 * invd ^ 2) * (u i) ^ 2 +
            (21 * invd ^ 2 - 16 * invd ^ 3) := by intro i; grind
        rw [finSum_congr hf, finSum_add, finSum_add, finSum_add, finSum_add,
            finSum_const_mul, finSum_const_mul, finSum_const_mul, finSum_const_mul, finSum_const]
        change (-8 : K) * sumPow6 u + 21 * sumPow4 u + (-42 * invd) * normSq u +
               (24 * invd ^ 2) * normSq u + natK d * (21 * invd ^ 2 - 16 * invd ^ 3) = _
        rw [hu]; grind
      rw [hexpand] at hsum_nn
      have hinv2016 := ((Std.LawfulOrderLT.lt_iff (0 : K) (2016 : K)⁻¹).mp (pos_inv_of_pos h2016_pos)).1
      have hsc := mul_nonneg_of hsum_nn hinv2016
      have h96d_ne : (96 * natK (K := K) d) ≠ 0 := by
        have h96p : (0 : K) < 96 := by grind
        have hp : (0 : K) < 96 * natK d := by
          have := OrderedRing.mul_lt_mul_of_pos_right h96p hd_pos; grind
        intro h0; rw [h0] at hp
        exact ((Std.LawfulOrderLT.lt_iff (0 : K) 0).mp hp).2 (Std.IsPreorder.le_refl 0)
      have h252d2_ne : (252 * (natK (K := K) d) ^ 2) ≠ 0 := by
        have hd2p : (0 : K) < (natK d) ^ 2 := by
          have := OrderedRing.mul_lt_mul_of_pos_right hd_pos hd_pos; grind
        have h252p : (0 : K) < 252 := by grind
        have hp : (0 : K) < 252 * (natK d) ^ 2 := by
          have := OrderedRing.mul_lt_mul_of_pos_right h252p hd2p; grind
        intro h0; rw [h0] at hp
        exact ((Std.LawfulOrderLT.lt_iff (0 : K) 0).mp hp).2 (Std.IsPreorder.le_refl 0)
      have hident :
          ((5 : K) / 576 - 1 / (96 * natK d) + 1 / (252 * (natK d) ^ 2)) -
          (5 * (1 : K) ^ 3 / 576 - 1 * sumPow4 u / 96 + sumPow6 u / 252) =
          (21 * (sumPow4 u - invd) - 8 * (sumPow6 u - invd ^ 2)) * (2016 : K)⁻¹ := by
        have := Field.inv_mul_cancel h96_ne
        have := Field.inv_mul_cancel h252_ne
        have := Field.inv_mul_cancel h576_ne
        have := Field.inv_mul_cancel h2016_ne
        have := Field.inv_mul_cancel h96d_ne
        have := Field.inv_mul_cancel h252d2_ne
        grind
      rw [← hident] at hsc
      have := (OrderedAdd.add_le_left_iff (5 * (1 : K) ^ 3 / 576 - 1 * sumPow4 u / 96 + sumPow6 u / 252)).mp hsc
      grind

/-- Theorem 2.3 (Exact Rational Arithmetic Certificates on Externally-Integrated Voronoi Constants):
    Verifies all 12 inequalities/identities on the exact rational Voronoi simplex moments
    (derived in `phase1_falsify.py` & `blind_review/audit_exact_math.py`) and `Z^d` `M_4`/`M_6` bounds. -/
theorem e8_vs_usq_exact_moment_certificates :
    let m2_e8 : K := 929 / 12960
    let m4_e8 : K := 110567 / 8553600
    let m6_e8 : K := 15018865 / 4483454976
    let m2_z8 : K := 1 / 12
    let m4_z8_min : K := 1 / 80
    let m4_z8_max : K := 19 / 960
    let m6_z8_min : K := 1 / 448
    let m6_z8_max : K := 10 / 1344
    m2_e8 < m2_z8 ∧
    m4_z8_min < m4_e8 ∧ m4_e8 < m4_z8_max ∧
    m4_z8_max / m4_z8_min = 19 / 12 ∧
    m6_z8_min < m6_e8 ∧ m6_e8 < m6_z8_max ∧
    m6_z8_max / m6_z8_min = 10 / 3 ∧
    m4_e8 / (m2_e8 ^ 2) - 3 = -(4597881 : K) / 9493451 ∧
    ((251 : K) / 26880) / ((173 : K) / 20160) = 753 / 692 ∧
    ((5 : K) / 576 - 1 / (96 * 3) + 1 / (252 * 9)) / (1 / 448) = 205 / 81 ∧
    ((5 : K) / 576 - 1 / (96 * 16) + 1 / (252 * 256)) / (1 / 448) = 173 / 48 ∧
    ((5 : K) / 576 - 1 / (96 * 24) + 1 / (252 * 576)) / (1 / 448) = 599 / 162 := by
  have h1 : (0 : K) < 1 := OrderedRing.zero_lt_one
  refine ⟨by grind, by grind, by grind, by grind, by grind, by grind, by grind,
          by grind, by grind, by grind, by grind, by grind⟩

end USQSeparation

/-! ### Part 4: Exact SO(3) Spherical-Harmonic Radiance-Field View-Angle Theorem (3DGS l = 0..3) -/

section SHDefs
variable {K : Type} [Field K]

/-- Squared real orthonormal spherical harmonics `4*pi * Y_{l,m}(x, y, z)^2` for `l = 0..3`. -/
def shSq16 (x y z : K) (i : Fin 16) : K :=
  match i.val with
  | 0  => 1
  | 1  => 3 * y ^ 2
  | 2  => 3 * z ^ 2
  | 3  => 3 * x ^ 2
  | 4  => 15 * x ^ 2 * y ^ 2
  | 5  => 15 * y ^ 2 * z ^ 2
  | 6  => 5 * (3 * z ^ 2 - 1) ^ 2 / 4
  | 7  => 15 * x ^ 2 * z ^ 2
  | 8  => 15 * (x ^ 2 - y ^ 2) ^ 2 / 4
  | 9  => 35 * y ^ 2 * (3 * x ^ 2 - y ^ 2) ^ 2 / 8
  | 10 => 105 * x ^ 2 * y ^ 2 * z ^ 2
  | 11 => 21 * y ^ 2 * (5 * z ^ 2 - 1) ^ 2 / 8
  | 12 => 7 * z ^ 2 * (5 * z ^ 2 - 3) ^ 2 / 4
  | 13 => 21 * x ^ 2 * (5 * z ^ 2 - 1) ^ 2 / 8
  | 14 => 105 * z ^ 2 * (x ^ 2 - y ^ 2) ^ 2 / 4
  | _  => 35 * x ^ 2 * (x ^ 2 - 3 * y ^ 2) ^ 2 / 8

def shBandNormSq0 (x y z : K) : K := shSq16 x y z 0
def shBandNormSq1 (x y z : K) : K := shSq16 x y z 1 + shSq16 x y z 2 + shSq16 x y z 3
def shBandNormSq2 (x y z : K) : K :=
  shSq16 x y z 4 + shSq16 x y z 5 + shSq16 x y z 6 + shSq16 x y z 7 + shSq16 x y z 8
def shBandNormSq3 (x y z : K) : K :=
  shSq16 x y z 9 + shSq16 x y z 10 + shSq16 x y z 11 + shSq16 x y z 12 +
  shSq16 x y z 13 + shSq16 x y z 14 + shSq16 x y z 15

theorem shSq16_0 (x y z : K) : shSq16 x y z 0 = 1 := rfl
theorem shSq16_1 (x y z : K) : shSq16 x y z 1 = 3 * y ^ 2 := rfl
theorem shSq16_2 (x y z : K) : shSq16 x y z 2 = 3 * z ^ 2 := rfl
theorem shSq16_3 (x y z : K) : shSq16 x y z 3 = 3 * x ^ 2 := rfl
theorem shSq16_4 (x y z : K) : shSq16 x y z 4 = 15 * x ^ 2 * y ^ 2 := rfl
theorem shSq16_5 (x y z : K) : shSq16 x y z 5 = 15 * y ^ 2 * z ^ 2 := rfl
theorem shSq16_6 (x y z : K) : shSq16 x y z 6 = 5 * (3 * z ^ 2 - 1) ^ 2 / 4 := rfl
theorem shSq16_7 (x y z : K) : shSq16 x y z 7 = 15 * x ^ 2 * z ^ 2 := rfl
theorem shSq16_8 (x y z : K) : shSq16 x y z 8 = 15 * (x ^ 2 - y ^ 2) ^ 2 / 4 := rfl
theorem shSq16_9 (x y z : K) : shSq16 x y z 9 = 35 * y ^ 2 * (3 * x ^ 2 - y ^ 2) ^ 2 / 8 := rfl
theorem shSq16_10 (x y z : K) : shSq16 x y z 10 = 105 * x ^ 2 * y ^ 2 * z ^ 2 := rfl
theorem shSq16_11 (x y z : K) : shSq16 x y z 11 = 21 * y ^ 2 * (5 * z ^ 2 - 1) ^ 2 / 8 := rfl
theorem shSq16_12 (x y z : K) : shSq16 x y z 12 = 7 * z ^ 2 * (5 * z ^ 2 - 3) ^ 2 / 4 := rfl
theorem shSq16_13 (x y z : K) : shSq16 x y z 13 = 21 * x ^ 2 * (5 * z ^ 2 - 1) ^ 2 / 8 := rfl
theorem shSq16_14 (x y z : K) : shSq16 x y z 14 = 105 * z ^ 2 * (x ^ 2 - y ^ 2) ^ 2 / 4 := rfl
theorem shSq16_15 (x y z : K) : shSq16 x y z 15 = 35 * x ^ 2 * (x ^ 2 - 3 * y ^ 2) ^ 2 / 8 := rfl

end SHDefs

section SO3RadianceField
variable {K : Type} [Field K] [IsCharP K 0]

/-- Theorem 3.1 (Exact Real SH Addition Theorem for Degrees `l = 0, 1, 2, 3`). -/
theorem sh_addition_theorem_l0_to_3 (x y z : K) (h : x ^ 2 + y ^ 2 + z ^ 2 = 1) :
    shBandNormSq0 x y z = 1 ∧
    shBandNormSq1 x y z = 3 ∧
    shBandNormSq2 x y z = 5 ∧
    shBandNormSq3 x y z = 7 := by
  have h4i : (4 : K)⁻¹ * 4 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 4 (by omega))
  have h8i : (8 : K)⁻¹ * 8 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 8 (by omega))
  unfold shBandNormSq0 shBandNormSq1 shBandNormSq2 shBandNormSq3
  rw [shSq16_0, shSq16_1, shSq16_2, shSq16_3, shSq16_4, shSq16_5, shSq16_6, shSq16_7,
      shSq16_8, shSq16_9, shSq16_10, shSq16_11, shSq16_12, shSq16_13, shSq16_14, shSq16_15]
  refine ⟨by grind, by grind, by grind, by grind⟩

def weightedNormSq16 (s0 s1 s2 s3 x y z : K) : K :=
  s0 ^ 2 * shBandNormSq0 x y z + s1 ^ 2 * shBandNormSq1 x y z +
  s2 ^ 2 * shBandNormSq2 x y z + s3 ^ 2 * shBandNormSq3 x y z

def alignedE8NormSqA (s0 s3 x y z : K) : K :=
  s0 ^ 2 * shBandNormSq0 x y z + s3 ^ 2 * shBandNormSq3 x y z

def alignedE8NormSqB (s1 s2 x y z : K) : K :=
  s1 ^ 2 * shBandNormSq1 x y z + s2 ^ 2 * shBandNormSq2 x y z

def naiveE8NormSqLo (s0 s1 s2 x y z : K) : K :=
  s0 ^ 2 * shBandNormSq0 x y z + s1 ^ 2 * shBandNormSq1 x y z +
  s2 ^ 2 * (shSq16 x y z 4 + shSq16 x y z 5 + shSq16 x y z 6 + shSq16 x y z 7)

def naiveE8NormSqHi (s2 s3 x y z : K) : K :=
  s2 ^ 2 * shSq16 x y z 8 + s3 ^ 2 * shBandNormSq3 x y z

def twoBlockM2 (m2 rA rB : K) : K := m2 * (rA + rB)
def twoBlockM4 (m2 m4 rA rB : K) : K := m4 * (rA ^ 2 + rB ^ 2) + 6 * m2 ^ 2 * rA * rB
def twoBlockM6 (m2 m4 m6 rA rB : K) : K :=
  m6 * (rA ^ 3 + rB ^ 3) + 15 * m4 * m2 * (rA ^ 2 * rB + rA * rB ^ 2)

/-- Theorem 3.2 (Exact `SO(3)` View-Angle `L^2, L^4, L^6` Isotropy of `BW_16` AND Aligned `E_8 × E_8`). -/
theorem so3_view_angle_isotropy_bw16_and_aligned_e8
    (m2 m4 m6 s0 s1 s2 s3 x1 y1 z1 x2 y2 z2 : K)
    (h1 : x1 ^ 2 + y1 ^ 2 + z1 ^ 2 = 1) (h2 : x2 ^ 2 + y2 ^ 2 + z2 ^ 2 = 1) :
    let r16_1 := weightedNormSq16 s0 s1 s2 s3 x1 y1 z1
    let r16_2 := weightedNormSq16 s0 s1 s2 s3 x2 y2 z2
    let rA1 := alignedE8NormSqA s0 s3 x1 y1 z1
    let rB1 := alignedE8NormSqB s1 s2 x1 y1 z1
    let rA2 := alignedE8NormSqA s0 s3 x2 y2 z2
    let rB2 := alignedE8NormSqB s1 s2 x2 y2 z2
    (m2 * r16_1 = m2 * r16_2 ∧ m4 * r16_1 ^ 2 = m4 * r16_2 ^ 2 ∧ m6 * r16_1 ^ 3 = m6 * r16_2 ^ 3) ∧
    (twoBlockM2 m2 rA1 rB1 = twoBlockM2 m2 rA2 rB2 ∧
     twoBlockM4 m2 m4 rA1 rB1 = twoBlockM4 m2 m4 rA2 rB2 ∧
     twoBlockM6 m2 m4 m6 rA1 rB1 = twoBlockM6 m2 m4 m6 rA2 rB2) := by
  have hb1 := sh_addition_theorem_l0_to_3 x1 y1 z1 h1
  have hb2 := sh_addition_theorem_l0_to_3 x2 y2 z2 h2
  dsimp only [weightedNormSq16, alignedE8NormSqA, alignedE8NormSqB, twoBlockM2, twoBlockM4, twoBlockM6]
  rw [hb1.1, hb1.2.1, hb1.2.2.1, hb1.2.2.2, hb2.1, hb2.2.1, hb2.2.2.1, hb2.2.2.2]
  exact ⟨⟨rfl, rfl, rfl⟩, ⟨rfl, rfl, rfl⟩⟩

def shSumPow4_16 (x y z : K) : K :=
  finSum (fun i : Fin 16 => (shSq16 x y z i) ^ 2)

/-- Theorem 3.3 (`USQ` Breaks `SO(3)` View-Angle `L^4` Isotropy on 3DGS SH):
    Exact concrete rational unit directions `(0, 0, 1)` vs `(3/5, 4/5, 0)` on `S^2`
    yield identical `L^2` (`w1_r2 = w2_r2 = 16`) yet strictly separated `L^4` (`m4_pole < m4_obliq`)! -/
theorem usq_breaks_so3_sh_l4_isotropy
    [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] :
    let w1_r2 : K := shBandNormSq0 0 0 1 + shBandNormSq1 0 0 1 + shBandNormSq2 0 0 1 + shBandNormSq3 0 0 1
    let w2_r2 : K := shBandNormSq0 (3/5) (4/5) 0 + shBandNormSq1 (3/5) (4/5) 0 +
                     shBandNormSq2 (3/5) (4/5) 0 + shBandNormSq3 (3/5) (4/5) 0
    let m4_pole : K := w1_r2 ^ 2 / 48 - shSumPow4_16 0 0 1 / 120
    let m4_obliq : K := w2_r2 ^ 2 / 48 - shSumPow4_16 (3/5) (4/5) 0 / 120
    w1_r2 = w2_r2 ∧ m4_pole < m4_obliq := by
  have h1 : (0 : K) < 1 := OrderedRing.zero_lt_one
  have hp1 : (0 : K) ^ 2 + 0 ^ 2 + 1 ^ 2 = 1 := by grind
  have hp2 : ((3 : K) / 5) ^ 2 + ((4 : K) / 5) ^ 2 + 0 ^ 2 = 1 := by grind
  have hb1 := sh_addition_theorem_l0_to_3 (0 : K) 0 1 hp1
  have hb2 := sh_addition_theorem_l0_to_3 ((3 : K) / 5) ((4 : K) / 5) 0 hp2
  dsimp only []
  rw [hb1.1, hb1.2.1, hb1.2.2.1, hb1.2.2.2, hb2.1, hb2.2.1, hb2.2.2.1, hb2.2.2.2]
  constructor
  · rfl
  · unfold shSumPow4_16
    rw [finSum_16, finSum_16]
    rw [shSq16_0, shSq16_1, shSq16_2, shSq16_3, shSq16_4, shSq16_5, shSq16_6, shSq16_7,
        shSq16_8, shSq16_9, shSq16_10, shSq16_11, shSq16_12, shSq16_13, shSq16_14, shSq16_15]
    rw [shSq16_0, shSq16_1, shSq16_2, shSq16_3, shSq16_4, shSq16_5, shSq16_6, shSq16_7,
        shSq16_8, shSq16_9, shSq16_10, shSq16_11, shSq16_12, shSq16_13, shSq16_14, shSq16_15]
    have h4i : (4 : K)⁻¹ * 4 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 4 (by omega))
    have h5i : (5 : K)⁻¹ * 5 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 5 (by omega))
    have h8i : (8 : K)⁻¹ * 8 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 8 (by omega))
    have h48i : (48 : K)⁻¹ * 48 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 48 (by omega))
    have h120i : (120 : K)⁻¹ * 120 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 120 (by omega))
    grind

/-- Theorem 3.4 (Naive `[0..7] | [8..15]` `E_8 × E_8` Blocking ALSO Breaks `SO(3)` `L^4` Isotropy!). -/
theorem naive_e8_blocking_breaks_so3_l4_isotropy
    (m2 m4 s0 s1 s2 s3 : K)
    (hs2 : s2 ≠ 0) (hkurt : m4 - 3 * m2 ^ 2 ≠ 0)
    (hswap : (s0 ^ 2 + 3 * s1 ^ 2 + 5 * s2 ^ 2) - (7 * s3 ^ 2) ≠ (15 : K) * s2 ^ 2 / 4) :
    let rLo1 := naiveE8NormSqLo s0 s1 s2 0 0 1
    let rHi1 := naiveE8NormSqHi s2 s3 0 0 1
    let rLo2 := naiveE8NormSqLo s0 s1 s2 1 0 0
    let rHi2 := naiveE8NormSqHi s2 s3 1 0 0
    twoBlockM2 m2 rLo1 rHi1 = twoBlockM2 m2 rLo2 rHi2 ∧
    twoBlockM4 m2 m4 rLo1 rHi1 ≠ twoBlockM4 m2 m4 rLo2 rHi2 := by
  have hp1 : (0 : K) ^ 2 + 0 ^ 2 + 1 ^ 2 = 1 := by grind
  have hp2 : (1 : K) ^ 2 + 0 ^ 2 + 0 ^ 2 = 1 := by grind
  have hb1 := sh_addition_theorem_l0_to_3 (0 : K) 0 1 hp1
  have hb2 := sh_addition_theorem_l0_to_3 (1 : K) 0 0 hp2
  dsimp only [naiveE8NormSqLo, naiveE8NormSqHi, twoBlockM2, twoBlockM4]
  have hy8_1 : shSq16 (0 : K) 0 1 8 = 0 := by unfold shSq16; grind
  have hy8_2 : shSq16 (1 : K) 0 0 8 = 15 / 4 := by unfold shSq16; grind
  have hsum2_1 : shSq16 (0 : K) 0 1 4 + shSq16 0 0 1 5 + shSq16 0 0 1 6 + shSq16 0 0 1 7 = 5 := by
    have := hb1.2.2.1; unfold shBandNormSq2 at this; rw [hy8_1] at this; grind
  have hsum2_2 : shSq16 (1 : K) 0 0 4 + shSq16 1 0 0 5 + shSq16 1 0 0 6 + shSq16 1 0 0 7 = 5 - 15 / 4 := by
    have := hb2.2.2.1; unfold shBandNormSq2 at this; rw [hy8_2] at this; grind
  rw [hb1.1, hb1.2.1, hb1.2.2.2, hb2.1, hb2.2.1, hb2.2.2.2, hy8_1, hy8_2, hsum2_1, hsum2_2]
  constructor
  · grind
  · intro heq
    have hfac :
        (m4 - 3 * m2 ^ 2) * ((15 : K) / 2) * s2 ^ 2 *
          ((s0 ^ 2 + 3 * s1 ^ 2 + 5 * s2 ^ 2) - 7 * s3 ^ 2 - (15 : K) * s2 ^ 2 / 4) = 0 := by
      grind
    have h15_ne : ((15 : K) / 2) ≠ 0 := by
      intro h0
      have h15 : (15 : K) = 0 := by grind
      exact ofNat_ne_zero (K := K) 15 (by omega) h15
    have hs2_sq_ne : s2 ^ 2 ≠ 0 := by
      intro h0
      have hinv := Field.inv_mul_cancel hs2
      have : s2⁻¹ * (s2⁻¹ * (s2 ^ 2)) = 1 := by grind
      rw [h0] at this
      have h10 : (1 : K) = 0 := by grind
      exact ofNat_ne_zero (K := K) 1 (by omega) h10
    have hswap' : (s0 ^ 2 + 3 * s1 ^ 2 + 5 * s2 ^ 2) - 7 * s3 ^ 2 - (15 : K) * s2 ^ 2 / 4 ≠ 0 := by
      intro h0; apply hswap; grind
    have hk_inv := Field.inv_mul_cancel hkurt
    have h15_inv := Field.inv_mul_cancel h15_ne
    have hs2_inv := Field.inv_mul_cancel hs2_sq_ne
    have hsw_inv := Field.inv_mul_cancel hswap'
    have h10 : (1 : K) = 0 := by grind
    exact ofNat_ne_zero (K := K) 1 (by omega) h10

/-- Theorem 3.4b (UNCONDITIONAL Naive `[0..7] | [8..15]` `E_8 × E_8` Breaking — ZERO `hswap` Side-Condition!):
    For EVERY choice of weights `(s0, s1, s2, s3)` with `s2 ≠ 0` and non-zero excess kurtosis `m4 - 3*m2^2 ≠ 0`,
    there exist two unit view directions `(x1,y1,z1), (x2,y2,z2) ∈ S^2` with IDENTICAL `L^2` yet STRICTLY DIFFERENT `L^4`!
    Proof: a non-constant quadratic in `t = shSq16 8` cannot agree at 3 distinct values `0`, `15/4`, `147/500`. -/
theorem naive_e8_blocking_breaks_so3_l4_isotropy_unconditional
    (m2 m4 s0 s1 s2 s3 : K) (hs2 : s2 ≠ 0) (hkurt : m4 - 3 * m2 ^ 2 ≠ 0) :
    ∃ x1 y1 z1 x2 y2 z2 : K,
      x1 ^ 2 + y1 ^ 2 + z1 ^ 2 = 1 ∧ x2 ^ 2 + y2 ^ 2 + z2 ^ 2 = 1 ∧
      twoBlockM2 m2 (naiveE8NormSqLo s0 s1 s2 x1 y1 z1) (naiveE8NormSqHi s2 s3 x1 y1 z1) =
      twoBlockM2 m2 (naiveE8NormSqLo s0 s1 s2 x2 y2 z2) (naiveE8NormSqHi s2 s3 x2 y2 z2) ∧
      twoBlockM4 m2 m4 (naiveE8NormSqLo s0 s1 s2 x1 y1 z1) (naiveE8NormSqHi s2 s3 x1 y1 z1) ≠
      twoBlockM4 m2 m4 (naiveE8NormSqLo s0 s1 s2 x2 y2 z2) (naiveE8NormSqHi s2 s3 x2 y2 z2) := by
  have h4i : (4 : K)⁻¹ * 4 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 4 (by omega))
  have h5i : (5 : K)⁻¹ * 5 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 5 (by omega))
  have hp1 : (0 : K) ^ 2 + 0 ^ 2 + 1 ^ 2 = 1 := by grind
  have hp2 : (1 : K) ^ 2 + 0 ^ 2 + 0 ^ 2 = 1 := by grind
  have hp3 : ((3 : K) / 5) ^ 2 + ((4 : K) / 5) ^ 2 + 0 ^ 2 = 1 := by grind
  have hb1 := sh_addition_theorem_l0_to_3 (0 : K) 0 1 hp1
  have hb2 := sh_addition_theorem_l0_to_3 (1 : K) 0 0 hp2
  have hb3 := sh_addition_theorem_l0_to_3 ((3 : K) / 5) ((4 : K) / 5) 0 hp3
  have hy8_1 : shSq16 (0 : K) 0 1 8 = 0 := by unfold shSq16; grind
  have hy8_2 : shSq16 (1 : K) 0 0 8 = 15 / 4 := by unfold shSq16; grind
  have hy8_3 : shSq16 ((3 : K) / 5) ((4 : K) / 5) 0 8 = 147 / 500 := by
    have h500i : (500 : K)⁻¹ * 500 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 500 (by omega))
    unfold shSq16; grind
  have hsum2_1 : shSq16 (0 : K) 0 1 4 + shSq16 0 0 1 5 + shSq16 0 0 1 6 + shSq16 0 0 1 7 = 5 := by
    have := hb1.2.2.1; unfold shBandNormSq2 at this; rw [hy8_1] at this; grind
  have hsum2_2 : shSq16 (1 : K) 0 0 4 + shSq16 1 0 0 5 + shSq16 1 0 0 6 + shSq16 1 0 0 7 = 5 - 15 / 4 := by
    have := hb2.2.2.1; unfold shBandNormSq2 at this; rw [hy8_2] at this; grind
  have hsum2_3 : shSq16 ((3 : K) / 5) ((4 : K) / 5) 0 4 + shSq16 (3/5) (4/5) 0 5 +
      shSq16 (3/5) (4/5) 0 6 + shSq16 (3/5) (4/5) 0 7 = 5 - 147 / 500 := by
    have := hb3.2.2.1; unfold shBandNormSq2 at this; rw [hy8_3] at this; grind
  by_cases hne12 : twoBlockM4 m2 m4 (naiveE8NormSqLo s0 s1 s2 0 0 1) (naiveE8NormSqHi s2 s3 0 0 1) ≠
                   twoBlockM4 m2 m4 (naiveE8NormSqLo s0 s1 s2 1 0 0) (naiveE8NormSqHi s2 s3 1 0 0)
  · refine ⟨0, 0, 1, 1, 0, 0, hp1, hp2, ?_, hne12⟩
    dsimp only [naiveE8NormSqLo, naiveE8NormSqHi, twoBlockM2]
    rw [hb1.1, hb1.2.1, hb1.2.2.2, hb2.1, hb2.2.1, hb2.2.2.2, hy8_1, hy8_2, hsum2_1, hsum2_2]; grind
  · refine ⟨0, 0, 1, 3 / 5, 4 / 5, 0, hp1, hp3, ?_, ?_⟩
    · dsimp only [naiveE8NormSqLo, naiveE8NormSqHi, twoBlockM2]
      rw [hb1.1, hb1.2.1, hb1.2.2.2, hb3.1, hb3.2.1, hb3.2.2.2, hy8_1, hy8_3, hsum2_1, hsum2_3]; grind
    · intro heq13
      have heq12 : twoBlockM4 m2 m4 (naiveE8NormSqLo s0 s1 s2 0 0 1) (naiveE8NormSqHi s2 s3 0 0 1) =
                   twoBlockM4 m2 m4 (naiveE8NormSqLo s0 s1 s2 1 0 0) (naiveE8NormSqHi s2 s3 1 0 0) :=
        Classical.byContradiction (fun h => hne12 h)
      dsimp only [naiveE8NormSqLo, naiveE8NormSqHi, twoBlockM4] at heq12 heq13
      rw [hb1.1, hb1.2.1, hb1.2.2.2, hb2.1, hb2.2.1, hb2.2.2.2, hy8_1, hy8_2, hsum2_1, hsum2_2] at heq12
      rw [hb1.1, hb1.2.1, hb1.2.2.2, hb3.1, hb3.2.1, hb3.2.2.2, hy8_1, hy8_3, hsum2_1, hsum2_3] at heq13
      have h500i : (500 : K)⁻¹ * 500 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 500 (by omega))
      -- Eliminating the linear term from heq12 and heq13 yields a nonzero multiple of (m4 - 3*m2^2) * s2^4 = 0!
      have hprod0 : (m4 - 3 * m2 ^ 2) * s2 ^ 4 = 0 := by
        have hzero : (254016 : K) * ((m4 - 3 * m2 ^ 2) * s2 ^ 4) = 0 := by grind
        exact eq_zero_of_mul_nat_eq_zero 254016 (by omega) hzero
      have hk_inv := Field.inv_mul_cancel hkurt
      have hs2_inv := Field.inv_mul_cancel hs2
      have h10 : (1 : K) = 0 := by grind
      exact ofNat_ne_zero (K := K) 1 (by omega) h10

end SO3RadianceField

/-! ### Part 4B: `O(3)_color × SO(3)_view` Commutativity, 240-Root `E8-Shell1` 7-Design & Finite-Rate Even-`M` Impossibility -/

section SO3E816BFoundations
variable {K : Type} [Field K] [IsCharP K 0]

/-- Matrix multiplication of a `3 × 3` color transform `U` on the left of a `3 × d` SH block `C`. -/
def matColorMul {d : Nat} (U : Fin 3 → Fin 3 → K) (C : Fin 3 → Fin d → K) : Fin 3 → Fin d → K :=
  fun c k => finSum (fun c' : Fin 3 => U c c' * C c' k)

/-- Right action of an orthogonal view-rotation matrix `D` (`C ↦ C D^T`) on a `3 × d` SH block `C`. -/
def matViewMulT {d : Nat} (C : Fin 3 → Fin d → K) (D : Fin d → Fin d → K) : Fin 3 → Fin d → K :=
  fun c j => finSum (fun k : Fin d => C c k * D j k)

/-- `3 × 3` channel covariance matrix `C C^T` of a `3 × d` SH AC block. -/
def colorCov3 {d : Nat} (C : Fin 3 → Fin d → K) : Fin 3 → Fin 3 → K :=
  fun c1 c2 => finSum (fun k : Fin d => C c1 k * C c2 k)

/-- Frobenius norm squared `‖C‖_F^2 = ∑_{c,k} C_{c,k}^2`. -/
def frobNormSq3 {d : Nat} (C : Fin 3 → Fin d → K) : K :=
  finSum (fun c : Fin 3 => finSum (fun k : Fin d => (C c k) ^ 2))

/-- Orthogonality predicate `M^T M = I` (`∑_r M_{r,i} M_{r,j} = δ_{ij}`). -/
def IsOrthMat {n : Nat} (M : Fin n → Fin n → K) : Prop :=
  ∀ i j : Fin n, finSum (fun r : Fin n => M r i * M r j) = if i = j then 1 else 0

omit [IsCharP K 0] in
/-- Theorem 4.1 (`O(3)_color × SO(3)_view` Commutativity, Exact `3×3` AC Covariance Invariance, & Energy Conservation):
    For ANY `3 × 3` color matrix `U`, ANY `d × d` orthogonal SH view rotation `D`, and ANY `3 × d` SH block `C`:
      1. `U (C D^T) = (U C) D^T` (exact color/view equivariance commutativity),
      2. `(C D^T)(C D^T)^T = C C^T` (so scene-global `3×3` AC-KLT is identically `SO(3)`-invariant!),
      3. If `U ∈ O(3)` (`IsOrthMat U`), then `‖U C‖_F^2 = ‖C‖_F^2` (exact radiance distortion preservation). -/
theorem o3_color_so3_view_commutativity_and_cov_invariance {d : Nat}
    (U : Fin 3 → Fin 3 → K) (D : Fin d → Fin d → K) (C : Fin 3 → Fin d → K)
    (hD : IsOrthMat D) (hU : IsOrthMat U) :
    (∀ c j, matColorMul U (matViewMulT C D) c j = matViewMulT (matColorMul U C) D c j) ∧
    (∀ c1 c2, colorCov3 (matViewMulT C D) c1 c2 = colorCov3 C c1 c2) ∧
    frobNormSq3 (matColorMul U C) = frobNormSq3 C := by
  refine ⟨?_, ?_, ?_⟩
  · intro c j
    unfold matColorMul matViewMulT
    have hL : finSum (fun c' : Fin 3 => U c c' * finSum (fun k : Fin d => C c' k * D j k)) =
        finSum (fun c' : Fin 3 => finSum (fun k : Fin d => U c c' * C c' k * D j k)) := by
      apply finSum_congr; intro c'; rw [← finSum_const_mul]
      apply finSum_congr; intro k; grind
    have hR : finSum (fun k : Fin d => finSum (fun c' : Fin 3 => U c c' * C c' k) * D j k) =
        finSum (fun k : Fin d => finSum (fun c' : Fin 3 => U c c' * C c' k * D j k)) := by
      apply finSum_congr; intro k; rw [← finSum_mul_const]
    rw [hL, hR, finSum_swap]
  · intro c1 c2
    unfold colorCov3 matViewMulT
    have hexp : ∀ j : Fin d,
        finSum (fun k1 : Fin d => C c1 k1 * D j k1) * finSum (fun k2 : Fin d => C c2 k2 * D j k2) =
        finSum (fun k1 : Fin d => finSum (fun k2 : Fin d => C c1 k1 * C c2 k2 * (D j k1 * D j k2))) := by
      intro j
      rw [← finSum_mul_const]
      apply finSum_congr; intro k1
      rw [← finSum_const_mul]
      apply finSum_congr; intro k2; grind
    rw [finSum_congr hexp, finSum_swap]
    apply finSum_congr; intro k1
    rw [finSum_swap]
    have hinner : ∀ k2 : Fin d,
        finSum (fun j : Fin d => C c1 k1 * C c2 k2 * (D j k1 * D j k2)) =
        if k2 = k1 then C c1 k1 * C c2 k2 else 0 := by
      intro k2
      rw [finSum_const_mul, hD k1 k2]
      by_cases h : k2 = k1
      · subst h; simp; grind
      · have hne : k1 ≠ k2 := fun e => h e.symm
        simp [h, hne]; grind
    rw [finSum_congr hinner, finSum_ite_eq k1 (fun k2 => C c1 k1 * C c2 k2)]
  · unfold frobNormSq3 matColorMul
    rw [finSum_swap]
    have hk : ∀ k : Fin d,
        finSum (fun c : Fin 3 => (finSum (fun c' : Fin 3 => U c c' * C c' k)) ^ 2) =
        finSum (fun c : Fin 3 => (C c k) ^ 2) := by
      intro k
      have hexp : ∀ c : Fin 3,
          (finSum (fun c' : Fin 3 => U c c' * C c' k)) ^ 2 =
          finSum (fun a : Fin 3 => finSum (fun b : Fin 3 => C a k * C b k * (U c a * U c b))) := by
        intro c
        have hsq : (finSum (fun c' : Fin 3 => U c c' * C c' k)) ^ 2 =
            finSum (fun a : Fin 3 => U c a * C a k) * finSum (fun b : Fin 3 => U c b * C b k) := by grind
        rw [hsq, ← finSum_mul_const]
        apply finSum_congr; intro a; rw [← finSum_const_mul]
        apply finSum_congr; intro b; grind
      rw [finSum_congr hexp, finSum_swap]
      apply finSum_congr; intro a
      rw [finSum_swap]
      have hinner : ∀ b : Fin 3,
          finSum (fun c : Fin 3 => C a k * C b k * (U c a * U c b)) =
          if b = a then C a k * C b k else 0 := by
        intro b
        rw [finSum_const_mul, hU a b]
        by_cases h : b = a
        · subst h; simp; grind
        · have hne : a ≠ b := fun e => h e.symm
          simp [h, hne]; grind
      rw [finSum_congr hinner, finSum_ite_eq a (fun b => C a k * C b k)]; grind
    rw [finSum_congr hk, finSum_swap]

/-- Standard `YCoCg` matrix (`[[1/4, 1/2, 1/4], [1/2, 0, -1/2], [-1/4, 1/2, -1/4]]`) is NOT orthogonal! -/
def matYCoCg : Fin 3 → Fin 3 → K
  | ⟨0, _⟩, ⟨0, _⟩ => 1 / 4 | ⟨0, _⟩, ⟨1, _⟩ => 1 / 2 | ⟨0, _⟩, ⟨2, _⟩ => 1 / 4
  | ⟨1, _⟩, ⟨0, _⟩ => 1 / 2 | ⟨1, _⟩, ⟨1, _⟩ => 0     | ⟨1, _⟩, ⟨2, _⟩ => -(1 / 2)
  | ⟨2, _⟩, ⟨0, _⟩ => -(1 / 4) | ⟨2, _⟩, ⟨1, _⟩ => 1 / 2 | ⟨2, _⟩, ⟨2, _⟩ => -(1 / 4)

theorem ycocg_not_orthogonal : ¬ IsOrthMat (matYCoCg (K := K)) := by
  intro h
  have h00 := h 0 0
  have h16i : (16 : K)⁻¹ * 16 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 16 (by omega))
  have h4i : (4 : K)⁻¹ * 4 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 4 (by omega))
  have h2i : (2 : K)⁻¹ * 2 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 2 (by omega))
  simp only [finSum, ↓reduceIte, matYCoCg] at h00
  have h0 : (5 : K) = 0 := by grind
  exact ofNat_ne_zero (K := K) 5 (by omega) h0

/-! #### Exact 240-Root `E_8` First-Shell (`E8-Shell1`) Spherical 7-Design Theorem -/

/-- Family-A (112 roots `(±1, ±1, 0^6)`) exact `p`-th directional moment sum. -/
def e8ShellASum (p : Nat) (u : Fin 8 → K) : K :=
  finSum (fun i : Fin 8 => finSum (fun j : Fin 8 =>
    if i.val < j.val then
      (u i + u j) ^ p + (u i - u j) ^ p + (-u i + u j) ^ p + (-u i - u j) ^ p
    else 0))

/-- Recursive sum over the full `2^d` sign hypercube `s ∈ {±1}^d`. -/
def hypercubeSum : (d : Nat) → ((Fin d → Bool) → K) → K
  | 0, f => f (fun i => Fin.elim0 i)
  | d + 1, f =>
    hypercubeSum d (fun s => f (fun i => if h : i.val < d then s ⟨i.val, h⟩ else false)) +
    hypercubeSum d (fun s => f (fun i => if h : i.val < d then s ⟨i.val, h⟩ else true))

/-- Signed inner product `∑_{i : Fin d} signVal(s i) * u i`. -/
def signedDot {d : Nat} (s : Fin d → Bool) (u : Fin d → K) : K :=
  finSum (fun i : Fin d => signVal (s i) * u i)

/-- Parity sign `∏_{i : Fin d} signVal(s i) ∈ {+1, -1}`. -/
def signProd : {d : Nat} → (Fin d → Bool) → K
  | 0, _ => 1
  | d + 1, s => signProd (fun i : Fin d => s i.castSucc) * signVal (s ⟨d, Nat.lt_succ_self d⟩)

/-- Family-B (128 roots `(±1/2)^8` with even number of minuses) exact `p`-th directional moment sum.
    Each `s : Fin 7 → Bool` determines `s_0..s_6` freely and forces `s_7 = signProd s`! -/
def e8ShellBSum (p : Nat) (u : Fin 8 → K) : K :=
  hypercubeSum 7 (fun s =>
    ((signedDot s (fun i : Fin 7 => u i.castSucc) + signProd s * u ⟨7, by omega⟩) / 2) ^ p)

/-- Total 240-root `E_8` first-shell `p`-th directional moment sum (`112` Family A + `128` Family B). -/
def e8Shell240Sum (p : Nat) (u : Fin 8 → K) : K :=
  e8ShellASum p u + e8ShellBSum p u

omit [IsCharP K 0] in
private theorem hypercubeSum_add {d : Nat} (f g : (Fin d → Bool) → K) :
    hypercubeSum d (fun s => f s + g s) = hypercubeSum d f + hypercubeSum d g := by
  induction d with
  | zero => simp [hypercubeSum]
  | succ d ih => simp only [hypercubeSum, ih]; grind

omit [IsCharP K 0] in
private theorem hypercubeSum_const_mul {d : Nat} (c : K) (f : (Fin d → Bool) → K) :
    hypercubeSum d (fun s => c * f s) = c * hypercubeSum d f := by
  induction d with
  | zero => simp [hypercubeSum]
  | succ d ih => simp only [hypercubeSum, ih]; grind

omit [IsCharP K 0] in
private theorem hypercubeSum_const {d : Nat} (c : K) :
    hypercubeSum d (fun _ => c) = (2 : K) ^ d * c := by
  induction d with
  | zero => simp [hypercubeSum]; grind
  | succ d ih => simp only [hypercubeSum, ih]; grind

omit [IsCharP K 0] in
private theorem hypercubeSum_congr {d : Nat} {f g : (Fin d → Bool) → K} (h : ∀ s, f s = g s) :
    hypercubeSum d f = hypercubeSum d g := by
  induction d with
  | zero => simp [hypercubeSum, h]
  | succ d ih =>
    simp only [hypercubeSum]
    rw [ih (fun s => h _), ih (fun s => h _)]

omit [IsCharP K 0] in
private theorem signedDot_snoc {d : Nat} (s : Fin d → Bool) (b : Bool) (u : Fin (d + 1) → K) :
    signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else b) u =
    signedDot s (fun i : Fin d => u i.castSucc) + signVal b * u ⟨d, Nat.lt_succ_self d⟩ := by
  unfold signedDot
  simp only [finSum, Nat.lt_irrefl, ↓reduceDIte]
  have hpre : finSum (fun i : Fin d =>
      signVal (K := K) (if h : i.castSucc.val < d then s ⟨i.castSucc.val, h⟩ else b) * u i.castSucc) =
      finSum (fun i : Fin d => signVal (K := K) (s i) * u i.castSucc) := by
    apply finSum_congr; intro i
    have hi : i.castSucc.val < d := i.isLt
    simp only [hi, ↓reduceDIte]
    rfl
  rw [hpre]

omit [IsCharP K 0] in
private theorem signProd_snoc {d : Nat} (s : Fin d → Bool) (b : Bool) :
    signProd (K := K) (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else b) =
    signProd s * signVal b := by
  simp only [signProd, Nat.lt_irrefl, ↓reduceDIte]
  have hpre : (fun i : Fin d => if h : i.castSucc.val < d then s ⟨i.castSucc.val, h⟩ else b) = s := by
    funext i; have hi : i.castSucc.val < d := i.isLt; simp only [hi, ↓reduceDIte]; rfl
  rw [hpre]

omit [IsCharP K 0] in
private theorem signProd_sq {d : Nat} (s : Fin d → Bool) : (signProd (K := K) s) ^ 2 = 1 := by
  induction d with
  | zero => simp [signProd]; grind
  | succ d ih =>
    simp only [signProd]
    have h1 := ih (fun i : Fin d => s i.castSucc)
    have h2 : (signVal (K := K) (s ⟨d, Nat.lt_succ_self d⟩)) ^ 2 = 1 := by
      cases s ⟨d, Nat.lt_succ_self d⟩ <;> simp [signVal] <;> grind
    grind

omit [IsCharP K 0] in
private theorem hc_parity_vanish_0 {d : Nat} (hd : 1 ≤ d) :
    hypercubeSum d (fun s => signProd (K := K) s) = 0 := by
  cases d with
  | zero => omega
  | succ d =>
    simp only [hypercubeSum]
    rw [← hypercubeSum_add]
    have hsim : ∀ s : Fin d → Bool,
        signProd (K := K) (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else false) +
        signProd (K := K) (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else true) = 0 := by
      intro s; rw [signProd_snoc, signProd_snoc]; simp [signVal]; grind
    rw [hypercubeSum_congr hsim, hypercubeSum_const]; grind

omit [IsCharP K 0] in
private theorem hc_parity_vanish_1 {d : Nat} (hd : 2 ≤ d) (u : Fin d → K) :
    hypercubeSum d (fun s => signProd s * signedDot s u) = 0 := by
  cases d with
  | zero => omega
  | succ d =>
    simp only [hypercubeSum]
    rw [← hypercubeSum_add]
    let u' : Fin d → K := fun i => u i.castSucc
    let a : K := u ⟨d, Nat.lt_succ_self d⟩
    have hsim : ∀ s : Fin d → Bool,
        signProd (K := K) (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else false) *
          signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else false) u +
        signProd (K := K) (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else true) *
          signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else true) u =
        (2 * a) * signProd s := by
      intro s; rw [signProd_snoc, signProd_snoc, signedDot_snoc, signedDot_snoc]
      change signProd s * signVal false * (signedDot s u' + signVal false * a) +
             signProd s * signVal true * (signedDot s u' + signVal true * a) = _
      simp [signVal]; grind
    rw [hypercubeSum_congr hsim, hypercubeSum_const_mul, hc_parity_vanish_0 (by omega)]; grind

omit [IsCharP K 0] in
private theorem hc_parity_vanish_2 {d : Nat} (hd : 3 ≤ d) (u : Fin d → K) :
    hypercubeSum d (fun s => signProd s * (signedDot s u) ^ 2) = 0 := by
  cases d with
  | zero => omega
  | succ d =>
    simp only [hypercubeSum]
    rw [← hypercubeSum_add]
    let u' : Fin d → K := fun i => u i.castSucc
    let a : K := u ⟨d, Nat.lt_succ_self d⟩
    have hsim : ∀ s : Fin d → Bool,
        signProd (K := K) (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else false) *
          (signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else false) u) ^ 2 +
        signProd (K := K) (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else true) *
          (signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else true) u) ^ 2 =
        (4 * a) * (signProd s * signedDot s u') := by
      intro s; rw [signProd_snoc, signProd_snoc, signedDot_snoc, signedDot_snoc]
      change signProd s * signVal false * (signedDot s u' + signVal false * a) ^ 2 +
             signProd s * signVal true * (signedDot s u' + signVal true * a) ^ 2 = _
      simp [signVal]; grind
    rw [hypercubeSum_congr hsim, hypercubeSum_const_mul, hc_parity_vanish_1 (by omega) u']; grind

omit [IsCharP K 0] in
private theorem hc_parity_vanish_3 {d : Nat} (hd : 4 ≤ d) (u : Fin d → K) :
    hypercubeSum d (fun s => signProd s * (signedDot s u) ^ 3) = 0 := by
  cases d with
  | zero => omega
  | succ d =>
    simp only [hypercubeSum]
    rw [← hypercubeSum_add]
    let u' : Fin d → K := fun i => u i.castSucc
    let a : K := u ⟨d, Nat.lt_succ_self d⟩
    have hsim : ∀ s : Fin d → Bool,
        signProd (K := K) (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else false) *
          (signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else false) u) ^ 3 +
        signProd (K := K) (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else true) *
          (signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else true) u) ^ 3 =
        (6 * a) * (signProd s * (signedDot s u') ^ 2) + (2 * a ^ 3) * signProd s := by
      intro s; rw [signProd_snoc, signProd_snoc, signedDot_snoc, signedDot_snoc]
      change signProd s * signVal false * (signedDot s u' + signVal false * a) ^ 3 +
             signProd s * signVal true * (signedDot s u' + signVal true * a) ^ 3 = _
      simp [signVal]; grind
    rw [hypercubeSum_congr hsim, hypercubeSum_add, hypercubeSum_const_mul, hypercubeSum_const_mul,
        hc_parity_vanish_2 (by omega) u', hc_parity_vanish_0 (by omega)]; grind

omit [IsCharP K 0] in
private theorem hc_parity_vanish_4 {d : Nat} (hd : 5 ≤ d) (u : Fin d → K) :
    hypercubeSum d (fun s => signProd s * (signedDot s u) ^ 4) = 0 := by
  cases d with
  | zero => omega
  | succ d =>
    simp only [hypercubeSum]
    rw [← hypercubeSum_add]
    let u' : Fin d → K := fun i => u i.castSucc
    let a : K := u ⟨d, Nat.lt_succ_self d⟩
    have hsim : ∀ s : Fin d → Bool,
        signProd (K := K) (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else false) *
          (signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else false) u) ^ 4 +
        signProd (K := K) (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else true) *
          (signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else true) u) ^ 4 =
        (8 * a) * (signProd s * (signedDot s u') ^ 3) + (8 * a ^ 3) * (signProd s * signedDot s u') := by
      intro s; rw [signProd_snoc, signProd_snoc, signedDot_snoc, signedDot_snoc]
      change signProd s * signVal false * (signedDot s u' + signVal false * a) ^ 4 +
             signProd s * signVal true * (signedDot s u' + signVal true * a) ^ 4 = _
      simp [signVal]; grind
    rw [hypercubeSum_congr hsim, hypercubeSum_add, hypercubeSum_const_mul, hypercubeSum_const_mul,
        hc_parity_vanish_3 (by omega) u', hc_parity_vanish_1 (by omega) u']; grind

omit [IsCharP K 0] in
private theorem hc_parity_vanish_5 {d : Nat} (hd : 6 ≤ d) (u : Fin d → K) :
    hypercubeSum d (fun s => signProd s * (signedDot s u) ^ 5) = 0 := by
  cases d with
  | zero => omega
  | succ d =>
    simp only [hypercubeSum]
    rw [← hypercubeSum_add]
    let u' : Fin d → K := fun i => u i.castSucc
    let a : K := u ⟨d, Nat.lt_succ_self d⟩
    have hsim : ∀ s : Fin d → Bool,
        signProd (K := K) (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else false) *
          (signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else false) u) ^ 5 +
        signProd (K := K) (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else true) *
          (signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else true) u) ^ 5 =
        (10 * a) * (signProd s * (signedDot s u') ^ 4) +
        (20 * a ^ 3) * (signProd s * (signedDot s u') ^ 2) +
        (2 * a ^ 5) * signProd s := by
      intro s; rw [signProd_snoc, signProd_snoc, signedDot_snoc, signedDot_snoc]
      change signProd s * signVal false * (signedDot s u' + signVal false * a) ^ 5 +
             signProd s * signVal true * (signedDot s u' + signVal true * a) ^ 5 = _
      simp [signVal]; grind
    rw [hypercubeSum_congr hsim, hypercubeSum_add, hypercubeSum_add,
        hypercubeSum_const_mul, hypercubeSum_const_mul, hypercubeSum_const_mul,
        hc_parity_vanish_4 (by omega) u', hc_parity_vanish_2 (by omega) u', hc_parity_vanish_0 (by omega)]; grind

omit [IsCharP K 0] in
private theorem hc_even_moments {d : Nat} (u : Fin d → K) :
    hypercubeSum d (fun s => (signedDot s u) ^ 2) = (2 : K) ^ d * normSq u ∧
    hypercubeSum d (fun s => (signedDot s u) ^ 4) =
      (2 : K) ^ d * (3 * (normSq u) ^ 2 - 2 * sumPow4 u) ∧
    hypercubeSum d (fun s => (signedDot s u) ^ 6) =
      (2 : K) ^ d * (15 * (normSq u) ^ 3 - 30 * normSq u * sumPow4 u + 16 * sumPow6 u) := by
  induction d with
  | zero =>
    simp [hypercubeSum, signedDot, normSq, sumPow4, sumPow6, finSum]; grind
  | succ d ih =>
    let u' : Fin d → K := fun i => u i.castSucc
    let a : K := u ⟨d, Nat.lt_succ_self d⟩
    rcases ih u' with ⟨ih2, ih4, ih6⟩
    have hn : normSq u = normSq u' + a ^ 2 := by unfold normSq; simp [finSum, u', a]
    have h4 : sumPow4 u = sumPow4 u' + a ^ 4 := by unfold sumPow4; simp [finSum, u', a]
    have h6 : sumPow6 u = sumPow6 u' + a ^ 6 := by unfold sumPow6; simp [finSum, u', a]
    refine ⟨?_, ?_, ?_⟩
    · simp only [hypercubeSum]
      rw [← hypercubeSum_add]
      have hsim : ∀ s : Fin d → Bool,
          (signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else false) u) ^ 2 +
          (signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else true) u) ^ 2 =
          2 * (signedDot s u') ^ 2 + 2 * a ^ 2 := by
        intro s; rw [signedDot_snoc, signedDot_snoc]
        change (signedDot s u' + signVal false * a) ^ 2 + (signedDot s u' + signVal true * a) ^ 2 = _
        simp [signVal]; grind
      rw [hypercubeSum_congr hsim, hypercubeSum_add, hypercubeSum_const_mul, hypercubeSum_const, ih2, hn]; grind
    · simp only [hypercubeSum]
      rw [← hypercubeSum_add]
      have hsim : ∀ s : Fin d → Bool,
          (signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else false) u) ^ 4 +
          (signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else true) u) ^ 4 =
          2 * (signedDot s u') ^ 4 + (12 * a ^ 2) * (signedDot s u') ^ 2 + 2 * a ^ 4 := by
        intro s; rw [signedDot_snoc, signedDot_snoc]
        change (signedDot s u' + signVal false * a) ^ 4 + (signedDot s u' + signVal true * a) ^ 4 = _
        simp [signVal]; grind
      rw [hypercubeSum_congr hsim, hypercubeSum_add, hypercubeSum_add,
          hypercubeSum_const_mul, hypercubeSum_const_mul, hypercubeSum_const, ih4, ih2, hn, h4]; grind
    · simp only [hypercubeSum]
      rw [← hypercubeSum_add]
      have hsim : ∀ s : Fin d → Bool,
          (signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else false) u) ^ 6 +
          (signedDot (fun i : Fin (d + 1) => if h : i.val < d then s ⟨i.val, h⟩ else true) u) ^ 6 =
          2 * (signedDot s u') ^ 6 + (30 * a ^ 2) * (signedDot s u') ^ 4 +
          (30 * a ^ 4) * (signedDot s u') ^ 2 + 2 * a ^ 6 := by
        intro s; rw [signedDot_snoc, signedDot_snoc]
        change (signedDot s u' + signVal false * a) ^ 6 + (signedDot s u' + signVal true * a) ^ 6 = _
        simp [signVal]; grind
      rw [hypercubeSum_congr hsim, hypercubeSum_add, hypercubeSum_add, hypercubeSum_add,
          hypercubeSum_const_mul, hypercubeSum_const_mul, hypercubeSum_const_mul,
          hypercubeSum_const, ih6, ih4, ih2, hn, h4, h6]; grind

omit [IsCharP K 0] in
private theorem finSum_upper_tri_sym {d : Nat} (f : Fin d → Fin d → K)
    (hsym : ∀ i j, f i j = f j i) :
    2 * finSum (fun i : Fin d => finSum (fun j : Fin d => if i.val < j.val then f i j else 0)) +
    finSum (fun i : Fin d => f i i) =
    finSum (fun i : Fin d => finSum (fun j : Fin d => f i j)) := by
  have h1 : finSum (fun i : Fin d => finSum (fun j : Fin d => if j.val < i.val then f i j else 0)) =
      finSum (fun i : Fin d => finSum (fun j : Fin d => if i.val < j.val then f i j else 0)) := by
    rw [finSum_swap]
    apply finSum_congr; intro j; apply finSum_congr; intro i
    rw [hsym i j]
  have hpart : ∀ i j : Fin d,
      f i j = (if i.val < j.val then f i j else 0) +
              (if j.val < i.val then f i j else 0) +
              (if j = i then f i j else 0) := by
    intro i j
    by_cases hlt : i.val < j.val
    · have hgt : ¬ j.val < i.val := by omega
      have hne : j ≠ i := fun e => by subst e; omega
      simp [hlt, hgt, hne]; grind
    · by_cases hgt : j.val < i.val
      · have hne : j ≠ i := fun e => by subst e; omega
        simp [hlt, hgt, hne]; grind
      · have heq : j = i := Fin.ext (by omega)
        simp [heq]; grind
  have htot : finSum (fun i : Fin d => finSum (fun j : Fin d => f i j)) =
      finSum (fun i : Fin d => finSum (fun j : Fin d => if i.val < j.val then f i j else 0)) +
      finSum (fun i : Fin d => finSum (fun j : Fin d => if j.val < i.val then f i j else 0)) +
      finSum (fun i : Fin d => f i i) := by
    have hsplit : ∀ i : Fin d,
        finSum (fun j : Fin d => f i j) =
        finSum (fun j : Fin d => if i.val < j.val then f i j else 0) +
        finSum (fun j : Fin d => if j.val < i.val then f i j else 0) + f i i := by
      intro i
      rw [finSum_congr (hpart i), finSum_add, finSum_add, finSum_ite_eq i (fun j => f i j)]
    rw [finSum_congr hsplit, finSum_add, finSum_add]
  rw [htot, h1]; grind

omit [IsCharP K 0] in
private theorem natK_8 : natK (K := K) 8 = 8 := by
  unfold natK; exact (Semiring.ofNat_eq_natCast 8).symm

/-- Theorem 4.2 (Exact 240-Root `E_8` First-Shell `E8-Shell1` Spherical 7-Design Isotropy):
    Over ANY characteristic-0 field `K` and for ALL `u : Fin 8 → K`:
      `∑_{r ∈ Φ(E_8)} ⟨r, u⟩^2 = 60 * ‖u‖^2`,
      `∑_{r ∈ Φ(E_8)} ⟨r, u⟩^4 = 36 * ‖u‖^4`,
      `∑_{r ∈ Φ(E_8)} ⟨r, u⟩^6 = 30 * ‖u‖^6`.
    Proves that the finite zero-CVP 240-root codebook used in `SO3-E8-16B` is an exact spherical 7-design! -/
theorem e8_first_shell_240_spherical_7_design (u : Fin 8 → K) :
    e8Shell240Sum 2 u = 60 * normSq u ∧
    e8Shell240Sum 4 u = 36 * (normSq u) ^ 2 ∧
    e8Shell240Sum 6 u = 30 * (normSq u) ^ 3 := by
  have h2i : (2 : K)⁻¹ * 2 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 2 (by omega))
  have h4i : (4 : K)⁻¹ * 4 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 4 (by omega))
  have h16i : (16 : K)⁻¹ * 16 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 16 (by omega))
  have h64i : (64 : K)⁻¹ * 64 = 1 := Field.inv_mul_cancel (ofNat_ne_zero 64 (by omega))
  -- Part A: 112 Family-A roots
  have hA2 : e8ShellASum 2 u = 28 * normSq u := by
    let f (i j : Fin 8) : K := (u i + u j) ^ 2 + (u i - u j) ^ 2 + (-u i + u j) ^ 2 + (-u i - u j) ^ 2
    have htri := finSum_upper_tri_sym f (fun i j => by dsimp only [f]; grind)
    have hdiag : finSum (fun i : Fin 8 => f i i) = 8 * normSq u := by
      have h : ∀ i : Fin 8, f i i = 8 * (u i) ^ 2 := fun i => by dsimp only [f]; grind
      rw [finSum_congr h, finSum_const_mul]; rfl
    have hfull : finSum (fun i : Fin 8 => finSum (fun j : Fin 8 => f i j)) = 64 * normSq u := by
      have h : ∀ i : Fin 8, finSum (fun j : Fin 8 => f i j) = 32 * (u i) ^ 2 + 4 * normSq u := by
        intro i
        have hi : ∀ j : Fin 8, f i j = 4 * (u i) ^ 2 + 4 * (u j) ^ 2 := fun j => by dsimp only [f]; grind
        rw [finSum_congr hi, finSum_add, finSum_const, natK_8, finSum_const_mul]; unfold normSq; grind
      rw [finSum_congr h, finSum_add, finSum_const_mul, finSum_const, natK_8]; unfold normSq; grind
    rw [hdiag, hfull] at htri
    change finSum (fun i : Fin 8 => finSum (fun j : Fin 8 => if i.val < j.val then f i j else 0)) = _
    grind
  have hA4 : e8ShellASum 4 u = 12 * (normSq u) ^ 2 + 16 * sumPow4 u := by
    let f (i j : Fin 8) : K := (u i + u j) ^ 4 + (u i - u j) ^ 4 + (-u i + u j) ^ 4 + (-u i - u j) ^ 4
    have htri := finSum_upper_tri_sym f (fun i j => by dsimp only [f]; grind)
    have hdiag : finSum (fun i : Fin 8 => f i i) = 32 * sumPow4 u := by
      have h : ∀ i : Fin 8, f i i = 32 * (u i) ^ 4 := fun i => by dsimp only [f]; grind
      rw [finSum_congr h, finSum_const_mul]; rfl
    have hfull : finSum (fun i : Fin 8 => finSum (fun j : Fin 8 => f i j)) =
        64 * sumPow4 u + 24 * (normSq u) ^ 2 := by
      have h : ∀ i : Fin 8, finSum (fun j : Fin 8 => f i j) =
          32 * (u i) ^ 4 + (24 * (u i) ^ 2) * normSq u + 4 * sumPow4 u := by
        intro i
        have hi : ∀ j : Fin 8, f i j = 4 * (u i) ^ 4 + (24 * (u i) ^ 2) * (u j) ^ 2 + 4 * (u j) ^ 4 :=
          fun j => by dsimp only [f]; grind
        rw [finSum_congr hi, finSum_add, finSum_add, finSum_const, natK_8,
            finSum_const_mul, finSum_const_mul]; unfold normSq sumPow4; grind
      rw [finSum_congr h, finSum_add, finSum_add, finSum_const_mul,
          finSum_mul_const, finSum_const_mul, finSum_const, natK_8]; unfold normSq sumPow4; grind
    rw [hdiag, hfull] at htri
    change finSum (fun i : Fin 8 => finSum (fun j : Fin 8 => if i.val < j.val then f i j else 0)) = _
    grind
  have hA6 : e8ShellASum 6 u = 60 * normSq u * sumPow4 u - 32 * sumPow6 u := by
    let f (i j : Fin 8) : K := (u i + u j) ^ 6 + (u i - u j) ^ 6 + (-u i + u j) ^ 6 + (-u i - u j) ^ 6
    have htri := finSum_upper_tri_sym f (fun i j => by dsimp only [f]; grind)
    have hdiag : finSum (fun i : Fin 8 => f i i) = 128 * sumPow6 u := by
      have h : ∀ i : Fin 8, f i i = 128 * (u i) ^ 6 := fun i => by dsimp only [f]; grind
      rw [finSum_congr h, finSum_const_mul]; rfl
    have hfull : finSum (fun i : Fin 8 => finSum (fun j : Fin 8 => f i j)) =
        64 * sumPow6 u + 120 * normSq u * sumPow4 u := by
      have h : ∀ i : Fin 8, finSum (fun j : Fin 8 => f i j) =
          32 * (u i) ^ 6 + (60 * (u i) ^ 4) * normSq u + (60 * (u i) ^ 2) * sumPow4 u + 4 * sumPow6 u := by
        intro i
        have hi : ∀ j : Fin 8, f i j =
            4 * (u i) ^ 6 + (60 * (u i) ^ 4) * (u j) ^ 2 + (60 * (u i) ^ 2) * (u j) ^ 4 + 4 * (u j) ^ 6 :=
          fun j => by dsimp only [f]; grind
        rw [finSum_congr hi, finSum_add, finSum_add, finSum_add, finSum_const, natK_8,
            finSum_const_mul, finSum_const_mul, finSum_const_mul]; unfold normSq sumPow4 sumPow6; grind
      rw [finSum_congr h, finSum_add, finSum_add, finSum_add, finSum_const_mul,
          finSum_mul_const, finSum_const_mul, finSum_mul_const, finSum_const_mul, finSum_const, natK_8]
      unfold normSq sumPow4 sumPow6; grind
    rw [hdiag, hfull] at htri
    change finSum (fun i : Fin 8 => finSum (fun j : Fin 8 => if i.val < j.val then f i j else 0)) = _
    grind
  -- Part B: 128 Family-B roots
  let u7 : Fin 7 → K := fun i => u i.castSucc
  let a : K := u ⟨7, by omega⟩
  have hn8 : normSq u = normSq u7 + a ^ 2 := by unfold normSq; simp [finSum, u7, a]
  have h48 : sumPow4 u = sumPow4 u7 + a ^ 4 := by unfold sumPow4; simp [finSum, u7, a]
  have h68 : sumPow6 u = sumPow6 u7 + a ^ 6 := by unfold sumPow6; simp [finSum, u7, a]
  rcases hc_even_moments u7 with ⟨hc2, hc4, hc6⟩
  have hp1 := hc_parity_vanish_1 (d := 7) (by omega) u7
  have hp3 := hc_parity_vanish_3 (d := 7) (by omega) u7
  have hp5 := hc_parity_vanish_5 (d := 7) (by omega) u7
  have hB2 : e8ShellBSum 2 u = 32 * normSq u := by
    unfold e8ShellBSum
    have hterm : ∀ s : Fin 7 → Bool,
        ((signedDot s u7 + signProd s * a) / 2) ^ 2 =
        (1 / 4 : K) * (signedDot s u7) ^ 2 + (a / 2) * (signProd s * signedDot s u7) + a ^ 2 / 4 := by
      intro s; have hsq := signProd_sq (K := K) s; grind
    rw [hypercubeSum_congr hterm, hypercubeSum_add, hypercubeSum_add,
        hypercubeSum_const_mul, hypercubeSum_const_mul, hypercubeSum_const, hc2, hp1, hn8]; grind
  have hB4 : e8ShellBSum 4 u = 24 * (normSq u) ^ 2 - 16 * sumPow4 u := by
    unfold e8ShellBSum
    have hterm : ∀ s : Fin 7 → Bool,
        ((signedDot s u7 + signProd s * a) / 2) ^ 4 =
        (1 / 16 : K) * (signedDot s u7) ^ 4 + (a / 4) * (signProd s * (signedDot s u7) ^ 3) +
        (3 * a ^ 2 / 8) * (signedDot s u7) ^ 2 + (a ^ 3 / 4) * (signProd s * signedDot s u7) + a ^ 4 / 16 := by
      intro s; have hsq := signProd_sq (K := K) s; grind
    rw [hypercubeSum_congr hterm, hypercubeSum_add, hypercubeSum_add, hypercubeSum_add, hypercubeSum_add,
        hypercubeSum_const_mul, hypercubeSum_const_mul, hypercubeSum_const_mul, hypercubeSum_const_mul,
        hypercubeSum_const, hc4, hc2, hp3, hp1, hn8, h48]; grind
  have hB6 : e8ShellBSum 6 u = 30 * (normSq u) ^ 3 - 60 * normSq u * sumPow4 u + 32 * sumPow6 u := by
    unfold e8ShellBSum
    have hterm : ∀ s : Fin 7 → Bool,
        ((signedDot s u7 + signProd s * a) / 2) ^ 6 =
        (1 / 64 : K) * (signedDot s u7) ^ 6 + (3 * a / 32) * (signProd s * (signedDot s u7) ^ 5) +
        (15 * a ^ 2 / 64) * (signedDot s u7) ^ 4 + (5 * a ^ 3 / 16) * (signProd s * (signedDot s u7) ^ 3) +
        (15 * a ^ 4 / 64) * (signedDot s u7) ^ 2 + (3 * a ^ 5 / 32) * (signProd s * signedDot s u7) + a ^ 6 / 64 := by
      intro s; have hsq := signProd_sq (K := K) s; grind
    rw [hypercubeSum_congr hterm, hypercubeSum_add, hypercubeSum_add, hypercubeSum_add,
        hypercubeSum_add, hypercubeSum_add, hypercubeSum_add,
        hypercubeSum_const_mul, hypercubeSum_const_mul, hypercubeSum_const_mul,
        hypercubeSum_const_mul, hypercubeSum_const_mul, hypercubeSum_const_mul,
        hypercubeSum_const, hc6, hc4, hc2, hp5, hp3, hp1, hn8, h48, h68]; grind
  unfold e8Shell240Sum
  rw [hA2, hB2, hA4, hB4, hA6, hB6]
  exact ⟨by grind, by grind, by grind⟩

end SO3E816BFoundations

/-! #### Exact Finite-Rate Even-`M` Central-Symmetry Impossibility Theorem -/

/-- Exact parity lemma: any involution `σ : Fin m → Fin m` has `#{i : σ i = i} ≡ m (mod 2)`! -/
theorem involution_fixed_point_parity {m : Nat} (σ : Fin m → Fin m) (hinvol : ∀ i, σ (σ i) = i) :
    (finSum (fun i : Fin m => if σ i = i then (1 : Int) else 0)) % 2 = (m : Int) % 2 := by
  -- Partition `Fin m` into fixed (`σ i = i`), lower-pair (`i < σ i`), and upper-pair (`σ i < i`)!
  let nFix : Int := finSum (fun i : Fin m => if σ i = i then (1 : Int) else 0)
  let nLo  : Int := finSum (fun i : Fin m => if i.val < (σ i).val then (1 : Int) else 0)
  let nHi  : Int := finSum (fun i : Fin m => if (σ i).val < i.val then (1 : Int) else 0)
  have hpart : ∀ i : Fin m,
      (1 : Int) = (if σ i = i then 1 else 0) +
                  (if i.val < (σ i).val then 1 else 0) +
                  (if (σ i).val < i.val then 1 else 0) := by
    intro i
    by_cases heq : σ i = i
    · simp [heq]
    · have hne : (σ i).val ≠ i.val := fun h => heq (Fin.ext h)
      by_cases hlt : i.val < (σ i).val
      · have hgt : ¬ (σ i).val < i.val := by omega
        simp [heq, hlt, hgt]
      · have hgt : (σ i).val < i.val := by omega
        simp [heq, hlt, hgt]
  have htot : (m : Int) = nFix + nLo + nHi := by
    have hm : finSum (fun _ : Fin m => (1 : Int)) = (m : Int) := by
      clear σ hinvol nFix nLo nHi hpart
      induction m with
      | zero => rfl
      | succ k ih => simp only [finSum, ih]; omega
    rw [← hm, finSum_int_congr hpart, finSum_int_add, finSum_int_add]
  have hpair : nHi = nLo := by
    dsimp only [nHi, nLo]
    rw [← finSum_int_bij σ σ hinvol hinvol (fun i => if (σ i).val < i.val then (1 : Int) else 0)]
    apply finSum_int_congr; intro i; rw [hinvol i]
  omega

/-- Every positive integer power of an even number `(2*k)^d` (`d ≥ 1`) is even. -/
theorem even_pow_is_even (k d : Nat) (hd : 1 ≤ d) : ∃ n : Nat, (2 * k) ^ d = 2 * n := by
  cases d with
  | zero => omega
  | succ d =>
    refine ⟨k * (2 * k) ^ d, ?_⟩
    rw [Nat.pow_succ, Nat.mul_comm ((2 * k) ^ d) (2 * k), Nat.mul_assoc]

/-- Theorem 4.3 (Finite-Rate Even-`M` Central-Symmetry Impossibility Law):
    For ANY even codebook cardinality `2 * n` (including `M^d` for EVERY even `M ≥ 2` and `d ≥ 1`)
    and ANY dimension `d`, NO injective codebook `f : Fin (2 * n) → (Fin d → Int)` can simultaneously
    contain the origin `0` AND be centrally symmetric (`-S = S`)! -/
theorem even_cardinality_centrally_symmetric_with_zero_impossible {n d : Nat}
    (f : Fin (2 * n) → (Fin d → Int))
    (hinj : ∀ i j, f i = f j → i = j)
    (hzero : ∃ i0, ∀ c, f i0 c = 0)
    (hsym : ∀ i, ∃ j, ∀ c, f j c = -(f i c)) :
    False := by
  let σ : Fin (2 * n) → Fin (2 * n) := fun i => Classical.choose (hsym i)
  have hσ_spec : ∀ i c, f (σ i) c = -(f i c) := fun i => Classical.choose_spec (hsym i)
  have hσ_invol : ∀ i, σ (σ i) = i := by
    intro i; apply hinj; funext c; rw [hσ_spec (σ i) c, hσ_spec i c]; omega
  rcases hzero with ⟨i0, hi0⟩
  have hfix_iff : ∀ i : Fin (2 * n), σ i = i ↔ i = i0 := by
    intro i; constructor
    · intro hfix; apply hinj; funext c
      have hc := hσ_spec i c; rw [hfix] at hc; rw [hi0 c]; omega
    · intro heq; rw [heq]; apply hinj; funext c; rw [hσ_spec i0 c, hi0 c]; omega
  have hcount : finSum (fun i : Fin (2 * n) => if σ i = i then (1 : Int) else 0) = 1 := by
    have hcongr : ∀ i : Fin (2 * n),
        (if σ i = i then (1 : Int) else 0) = (if i = i0 then (1 : Int) else 0) := by
      intro i; by_cases h : i = i0
      · have h1 := (hfix_iff i).mpr h
        rw [ite_eq_left_of_eq_true _ _ (eq_true h1), ite_eq_left_of_eq_true _ _ (eq_true h)]
      · have h1 : σ i ≠ i := fun e => h ((hfix_iff i).mp e)
        rw [ite_eq_right_of_eq_false _ _ (eq_false h1), ite_eq_right_of_eq_false _ _ (eq_false h)]
    rw [finSum_int_congr hcongr, finSum_int_ite_eq i0 (fun _ => (1 : Int))]
  have hpar := involution_fixed_point_parity σ hσ_invol
  rw [hcount] at hpar
  omega

/-! ### Part 5: Concrete `Rat` Non-Vacuity Instantiation Witness -/

/-- Proves that all abstract ordered-field typeclass hypotheses are concretely satisfied by `Rat`. -/
theorem rat_nonvacuity_witness :
    let m2_e8 : Rat := 929 / 12960
    let m4_e8 : Rat := 110567 / 8553600
    (1 : Rat) / 80 < m4_e8 ∧ m4_e8 < 19 / 960 ∧
    twoBlockM4 m2_e8 m4_e8 (naiveE8NormSqLo 1 1 1 0 0 1) (naiveE8NormSqHi 1 1 0 0 1) ≠
    twoBlockM4 m2_e8 m4_e8 (naiveE8NormSqLo 1 1 1 1 0 0) (naiveE8NormSqHi 1 1 1 0 0) := by
  have hcert := e8_vs_usq_exact_moment_certificates (K := Rat)
  have hnaive := naive_e8_blocking_breaks_so3_l4_isotropy (K := Rat)
    (929 / 12960) (110567 / 8553600) 1 1 1 1
    (by decide) (by grind) (by grind)
  exact ⟨hcert.2.1, hcert.2.2.1, hnaive.2⟩

end SO3DesignQuant

open SO3DesignQuant
