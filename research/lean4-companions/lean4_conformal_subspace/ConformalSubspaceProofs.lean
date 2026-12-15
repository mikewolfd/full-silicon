module

public import ConformalSubspaceDefs

@[expose] public section

/-!
# ConformalSubspaceProofs
Complete, machine-checked Mathlib v4.36.0 proofs matching `ConformalSubspaceSpec.lean`
declaration-for-declaration (18 exported theorems across 5 families, zero `sorry`,
zero `admit`, zero `native_decide`, zero `Lean.ofReduceBool`, axioms strictly within
`[propext, Classical.choice, Quot.sound]`).
-/

open scoped BigOperators Matrix
open ConformalSubspace

/-! ### Private Shared Euclidean, Matrix & Analytic Helpers -/

private lemma vecNormSq_nonneg {d : ℕ} (x : Fin d → ℝ) : 0 ≤ vecNormSq x := by
  unfold vecNormSq dotProduct
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg (x i)

private lemma vecNorm_nonneg {d : ℕ} (x : Fin d → ℝ) : 0 ≤ vecNorm x :=
  Real.sqrt_nonneg _

private lemma vecNorm_sq {d : ℕ} (x : Fin d → ℝ) : (vecNorm x) ^ 2 = vecNormSq x :=
  Real.sq_sqrt (vecNormSq_nonneg x)

private lemma vecNormSq_eq_zero_iff {d : ℕ} (x : Fin d → ℝ) : vecNormSq x = 0 ↔ x = 0 := by
  constructor
  · intro h
    ext i
    have hnn : ∀ j ∈ (Finset.univ : Finset (Fin d)), 0 ≤ x j * x j :=
      fun j _ => mul_self_nonneg (x j)
    have h0 := (Finset.sum_eq_zero_iff_of_nonneg hnn).mp h i (Finset.mem_univ i)
    exact mul_self_eq_zero.mp h0
  · intro h; subst h; simp [vecNormSq]

private lemma vecNormSq_pos_of_ne_zero {d : ℕ} {x : Fin d → ℝ} (hx : x ≠ 0) :
    0 < vecNormSq x := by
  rcases lt_or_eq_of_le (vecNormSq_nonneg x) with h | h
  · exact h
  · exact absurd ((vecNormSq_eq_zero_iff x).mp h.symm) hx

private lemma vecNorm_pos_of_ne_zero {d : ℕ} {x : Fin d → ℝ} (hx : x ≠ 0) :
    0 < vecNorm x :=
  Real.sqrt_pos.mpr (vecNormSq_pos_of_ne_zero hx)

private lemma vecNorm_eq_zero_iff {d : ℕ} (x : Fin d → ℝ) : vecNorm x = 0 ↔ x = 0 := by
  unfold vecNorm
  rw [Real.sqrt_eq_zero (vecNormSq_nonneg x), vecNormSq_eq_zero_iff]

private lemma vecNormSq_smul {d : ℕ} (c : ℝ) (x : Fin d → ℝ) :
    vecNormSq (c • x) = c ^ 2 * vecNormSq x := by
  unfold vecNormSq
  simp only [dotProduct_smul, smul_dotProduct, smul_eq_mul]
  ring

private lemma vecNorm_smul {d : ℕ} (c : ℝ) (x : Fin d → ℝ) :
    vecNorm (c • x) = |c| * vecNorm x := by
  unfold vecNorm
  rw [vecNormSq_smul, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

private lemma vecNorm_smul_nonneg {d : ℕ} {c : ℝ} (hc : 0 ≤ c) (x : Fin d → ℝ) :
    vecNorm (c • x) = c * vecNorm x := by
  rw [vecNorm_smul, abs_of_nonneg hc]

private lemma dotProduct_cauchy_schwarz {d : ℕ} (x y : Fin d → ℝ) :
    (dotProduct x y) ^ 2 ≤ vecNormSq x * vecNormSq y := by
  by_cases hy : y = 0
  · subst hy; simp [vecNormSq]
  · have hypos : 0 < vecNormSq y := vecNormSq_pos_of_ne_zero hy
    let t : ℝ := dotProduct x y / vecNormSq y
    have hnn : 0 ≤ vecNormSq (x - t • y) := vecNormSq_nonneg _
    have hexp : vecNormSq (x - t • y) =
        vecNormSq x - 2 * t * dotProduct x y + t ^ 2 * vecNormSq y := by
      unfold vecNormSq
      simp only [dotProduct_sub, sub_dotProduct, dotProduct_smul, smul_dotProduct,
        smul_eq_mul, dotProduct_comm y x]
      ring
    rw [hexp] at hnn
    have hmul : 0 ≤ (vecNormSq x - 2 * t * dotProduct x y + t ^ 2 * vecNormSq y) *
        vecNormSq y := mul_nonneg hnn (le_of_lt hypos)
    have hsimp : (vecNormSq x - 2 * t * dotProduct x y + t ^ 2 * vecNormSq y) *
        vecNormSq y = vecNormSq x * vecNormSq y - (dotProduct x y) ^ 2 := by
      dsimp only [t]
      field_simp [ne_of_gt hypos]
      ring
    linarith

private lemma abs_dotProduct_le_vecNorm_mul {d : ℕ} (x y : Fin d → ℝ) :
    |dotProduct x y| ≤ vecNorm x * vecNorm y := by
  have hsq : |dotProduct x y| ^ 2 ≤ (vecNorm x * vecNorm y) ^ 2 := by
    rw [sq_abs, mul_pow, vecNorm_sq, vecNorm_sq]
    exact dotProduct_cauchy_schwarz x y
  have h1 : 0 ≤ |dotProduct x y| := abs_nonneg _
  have h2 : 0 ≤ vecNorm x * vecNorm y := mul_nonneg (vecNorm_nonneg x) (vecNorm_nonneg y)
  nlinarith

private lemma vecNorm_add_le {d : ℕ} (x y : Fin d → ℝ) :
    vecNorm (x + y) ≤ vecNorm x + vecNorm y := by
  have hcs := abs_dotProduct_le_vecNorm_mul x y
  have hle : dotProduct x y ≤ vecNorm x * vecNorm y := le_trans (le_abs_self _) hcs
  have hsq : vecNormSq (x + y) ≤ (vecNorm x + vecNorm y) ^ 2 := by
    have hexp : vecNormSq (x + y) = vecNormSq x + 2 * dotProduct x y + vecNormSq y := by
      unfold vecNormSq
      simp only [dotProduct_add, add_dotProduct, dotProduct_comm y x]
      ring
    rw [hexp]
    have hx := vecNorm_sq x
    have hy := vecNorm_sq y
    nlinarith
  have hnn : 0 ≤ vecNorm x + vecNorm y := add_nonneg (vecNorm_nonneg x) (vecNorm_nonneg y)
  calc vecNorm (x + y) = Real.sqrt (vecNormSq (x + y)) := rfl
    _ ≤ Real.sqrt ((vecNorm x + vecNorm y) ^ 2) := Real.sqrt_le_sqrt hsq
    _ = vecNorm x + vecNorm y := Real.sqrt_sq hnn

private lemma vecNorm_sub_le_add {d : ℕ} (x y : Fin d → ℝ) :
    vecNorm x - vecNorm y ≤ vecNorm (x + y) := by
  have h := vecNorm_add_le (x + y) (-y)
  have heq : (x + y) + (-y) = x := by ext i; simp
  have hneg : vecNorm (-y) = vecNorm y := by
    unfold vecNorm vecNormSq
    simp
  rw [heq, hneg] at h
  linarith

private lemma vecRms_eq_vecNorm_div_sqrt {D : ℕ} (_hD : 1 ≤ D) (v : Fin D → ℝ) :
    vecRms v = vecNorm v / Real.sqrt (D : ℝ) := by
  unfold vecRms vecNorm
  rw [Real.sqrt_div (vecNormSq_nonneg v)]

private lemma vecRms_nonneg {D : ℕ} (v : Fin D → ℝ) : 0 ≤ vecRms v :=
  Real.sqrt_nonneg _

private lemma vecRms_add_le {D : ℕ} (hD : 1 ≤ D) (x y : Fin D → ℝ) :
    vecRms (x + y) ≤ vecRms x + vecRms y := by
  rw [vecRms_eq_vecNorm_div_sqrt hD, vecRms_eq_vecNorm_div_sqrt hD,
    vecRms_eq_vecNorm_div_sqrt hD, ← add_div]
  have hsD : 0 < Real.sqrt (D : ℝ) := Real.sqrt_pos.mpr (by exact_mod_cast hD)
  exact div_le_div_of_nonneg_right (vecNorm_add_le x y) (le_of_lt hsD)

private lemma dotProduct_mulVec_left {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (v : Fin n → ℝ) (u : Fin m → ℝ) :
    dotProduct (A *ᵥ v) u = dotProduct v (Aᵀ *ᵥ u) := by
  simp only [dotProduct, Matrix.mulVec, Matrix.transpose_apply, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  ring

private lemma vecMulVec_mulVec_eq {m d : ℕ} (u : Fin m → ℝ) (v x : Fin d → ℝ) :
    Matrix.vecMulVec u v *ᵥ x = (dotProduct v x) • u := by
  ext i
  simp only [Matrix.mulVec, dotProduct, Matrix.vecMulVec_apply, Pi.smul_apply, smul_eq_mul]
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

private lemma matFrobSq_eq_sum_vecNormSq {m K : ℕ} (A : Matrix (Fin m) (Fin K) ℝ) :
    matFrobSq A = ∑ r : Fin m, vecNormSq (A r) := by
  unfold matFrobSq vecNormSq dotProduct
  refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun c _ => ?_
  ring

private lemma matFrobSq_nonneg {m n : Type*} [Fintype m] [Fintype n] (A : Matrix m n ℝ) :
    0 ≤ matFrobSq A := by
  unfold matFrobSq
  exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg (A i j)

private lemma quadWeightLoss_eq_sum_quad {m K : ℕ}
    (ΔW : Matrix (Fin m) (Fin K) ℝ) (H : Matrix (Fin K) (Fin K) ℝ) :
    quadWeightLoss ΔW H = ∑ r : Fin m, dotProduct (ΔW r) (H *ᵥ ΔW r) := by
  unfold quadWeightLoss
  simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply,
    dotProduct, Matrix.mulVec]
  refine Finset.sum_congr rfl fun r _ => ?_
  simp only [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => ?_
  ring

private lemma log_one_add_pos {x : ℝ} (hx : 0 < x) : 0 < Real.log (x + 1) :=
  Real.log_pos (by linarith)

private lemma pidHorizon_pos {cSat x : ℝ} (hc : 0 < cSat) (hx : 0 < x) :
    0 < pidHorizon cSat x :=
  div_pos (mul_pos hc hx) (log_one_add_pos hx)

private lemma pidHorizon_strictMono {cSat x y : ℝ} (hc : 0 < cSat) (hx : 0 < x) (hxy : x < y) :
    pidHorizon cSat x < pidHorizon cSat y := by
  have hy : 0 < y := lt_trans hx hxy
  have hlogx : 0 < Real.log (x + 1) := log_one_add_pos hx
  have hlogy : 0 < Real.log (y + 1) := log_one_add_pos hy
  unfold pidHorizon
  rw [div_lt_div_iff₀ hlogx hlogy]
  have hz_pos : 0 < (y + 1) / (x + 1) := div_pos (by linarith) (by linarith)
  have hz_ne : (y + 1) / (x + 1) ≠ 1 := by
    intro h
    have : y + 1 = x + 1 := (div_eq_one_iff_eq (by linarith : x + 1 ≠ 0)).mp h
    linarith
  have hw_pos : 0 < 1 / (x + 1) := div_pos one_pos (by linarith)
  have hw_ne : 1 / (x + 1) ≠ 1 := by
    intro h
    have : (1 : ℝ) = x + 1 := (div_eq_one_iff_eq (by linarith : x + 1 ≠ 0)).mp h
    linarith
  have hz := Real.log_lt_sub_one_of_pos hz_pos hz_ne
  have hw := Real.log_lt_sub_one_of_pos hw_pos hw_ne
  rw [Real.log_div (by linarith) (by linarith)] at hz
  rw [Real.log_div one_ne_zero (by linarith), Real.log_one] at hw
  have hp : 0 < x / y := div_pos hx hy
  have hq : 0 < (y - x) / y := div_pos (sub_pos.mpr hxy) hy
  have h1 := mul_lt_mul_of_pos_left hz hp
  have h2 := mul_lt_mul_of_pos_left hw hq
  have hsum := add_lt_add h1 h2
  have hrhs : (x / y) * ((y + 1) / (x + 1) - 1) + ((y - x) / y) * (1 / (x + 1) - 1) = 0 := by
    field_simp [ne_of_gt hy, show x + 1 ≠ 0 by linarith]
    ring
  rw [hrhs] at hsum
  have hlhs : (x / y) * (Real.log (y + 1) - Real.log (x + 1)) +
      ((y - x) / y) * (0 - Real.log (x + 1)) =
      (x * Real.log (y + 1) - y * Real.log (x + 1)) / y := by
    field_simp [ne_of_gt hy]
    ring
  rw [hlhs, div_lt_iff₀ hy, zero_mul] at hsum
  nlinarith

private lemma pidHorizon_mono {cSat x y : ℝ} (hc : 0 < cSat) (hx : 0 < x) (hxy : x ≤ y) :
    pidHorizon cSat x ≤ pidHorizon cSat y := by
  rcases lt_or_eq_of_le hxy with h | rfl
  · exact le_of_lt (pidHorizon_strictMono hc hx h)
  · exact le_refl _

/-! ### Family 1 Proofs (`F1.1` – `F1.4`) -/

theorem thm_f1_1_pid_saturation_horizon_and_tan_thresholds :
    (∀ cSat x : ℝ, 0 < cSat → 0 < x → 0 < pidHorizon cSat x) ∧
    (∀ cSat x y : ℝ, 0 < cSat → 0 < x → x < y →
      pidHorizon cSat x < pidHorizon cSat y) ∧
    (∀ kI kD α r uD : ℝ, 0 < kI → 0 ≤ kD → 0 < α → α < 1 → |uD| ≤ kD * α →
      0 < pidSmoothUpperThresh kI kD ∧ pidSmoothUpperThresh kI kD < 1 ∧
      0 < pidSmoothLowerThresh kI kD α ∧ pidSmoothLowerThresh kI kD α < 1 ∧
      (pidSmoothUpperThresh kI kD ≤ r → r < 1 → α - pidTanTerm kI α r - uD ≤ 0) ∧
      (-1 < r → r ≤ -pidSmoothLowerThresh kI kD α → 1 ≤ α - pidTanTerm kI α r - uD)) ∧
    (pidSmoothUpperThresh (3 / 4) (7 / 20) < (3 / 4 : ℝ) ∧
      (3 / 4 : ℝ) < (99 / 100 : ℝ) ∧
      pidSmoothLowerThresh (3 / 4) (7 / 20) (1 / 20) < (99 / 100 : ℝ)) := by
  refine ⟨fun cSat x hc hx => pidHorizon_pos hc hx,
    fun cSat x y hc hx hxy => pidHorizon_strictMono hc hx hxy, ?_, ?_⟩
  · intro kI kD α r uD hkI hkD hα0 hα1 huD
    have hpi : 0 < Real.pi := Real.pi_pos
    have hpi2 : 0 < Real.pi / 2 := half_pos hpi
    have ha_pos : 0 < (1 + kD) / kI := div_pos (by linarith) hkI
    have hb_pos : 0 < (1 - α + kD * α) / (kI * α) :=
      div_pos (by nlinarith) (mul_pos hkI hα0)
    have hrp_pos : 0 < pidSmoothUpperThresh kI kD := by
      unfold pidSmoothUpperThresh
      exact mul_pos (div_pos (by norm_num) hpi) (Real.arctan_pos.mpr ha_pos)
    have hrp_lt1 : pidSmoothUpperThresh kI kD < 1 := by
      unfold pidSmoothUpperThresh
      have hlt : Real.arctan ((1 + kD) / kI) < Real.pi / 2 := Real.arctan_lt_pi_div_two _
      have := mul_lt_mul_of_pos_left hlt (div_pos (by norm_num : (0 : ℝ) < 2) hpi)
      have h1 : (2 / Real.pi) * (Real.pi / 2) = 1 := by field_simp [ne_of_gt hpi]
      linarith
    have hrm_pos : 0 < pidSmoothLowerThresh kI kD α := by
      unfold pidSmoothLowerThresh
      exact mul_pos (div_pos (by norm_num) hpi) (Real.arctan_pos.mpr hb_pos)
    have hrm_lt1 : pidSmoothLowerThresh kI kD α < 1 := by
      unfold pidSmoothLowerThresh
      have hlt : Real.arctan ((1 - α + kD * α) / (kI * α)) < Real.pi / 2 :=
        Real.arctan_lt_pi_div_two _
      have := mul_lt_mul_of_pos_left hlt (div_pos (by norm_num : (0 : ℝ) < 2) hpi)
      have h1 : (2 / Real.pi) * (Real.pi / 2) = 1 := by field_simp [ne_of_gt hpi]
      linarith
    refine ⟨hrp_pos, hrp_lt1, hrm_pos, hrm_lt1, ?_, ?_⟩
    · intro hr_ge hr_lt
      have hθ0 : Real.arctan ((1 + kD) / kI) ≤ Real.pi / 2 * r := by
        unfold pidSmoothUpperThresh at hr_ge
        have hmul := mul_le_mul_of_nonneg_left hr_ge (le_of_lt hpi2)
        have heq : (Real.pi / 2) * ((2 / Real.pi) * Real.arctan ((1 + kD) / kI)) =
            Real.arctan ((1 + kD) / kI) := by
          field_simp [ne_of_gt hpi]
        linarith
      have hmem1 : Real.arctan ((1 + kD) / kI) ∈ Set.Ioo (-(Real.pi / 2)) (Real.pi / 2) :=
        ⟨lt_trans (neg_lt_zero.mpr hpi2) (Real.arctan_pos.mpr ha_pos),
         Real.arctan_lt_pi_div_two _⟩
      have hmem2 : Real.pi / 2 * r ∈ Set.Ioo (-(Real.pi / 2)) (Real.pi / 2) := by
        constructor
        · have : 0 < Real.pi / 2 * r := mul_pos hpi2 (lt_of_lt_of_le hrp_pos hr_ge)
          linarith
        · nlinarith
      have htan : (1 + kD) / kI ≤ Real.tan (Real.pi / 2 * r) := by
        rw [← Real.tan_arctan ((1 + kD) / kI)]
        exact Real.strictMonoOn_tan.monotoneOn hmem1 hmem2 hθ0
      have huI : (1 + kD) * α ≤ pidTanTerm kI α r := by
        unfold pidTanTerm
        have h1 : 1 + kD ≤ Real.tan (Real.pi / 2 * r) * kI := (div_le_iff₀ hkI).mp htan
        nlinarith
      have huD_lo : -(kD * α) ≤ uD := (abs_le.mp huD).1
      linarith
    · intro hr_gt hr_le
      have hθ0 : Real.pi / 2 * r ≤ -Real.arctan ((1 - α + kD * α) / (kI * α)) := by
        unfold pidSmoothLowerThresh at hr_le
        have hmul := mul_le_mul_of_nonneg_left hr_le (le_of_lt hpi2)
        have heq : (Real.pi / 2) * (-((2 / Real.pi) * Real.arctan ((1 - α + kD * α) / (kI * α)))) =
            -Real.arctan ((1 - α + kD * α) / (kI * α)) := by
          field_simp [ne_of_gt hpi]
        linarith
      have hmem1 : Real.pi / 2 * r ∈ Set.Ioo (-(Real.pi / 2)) (Real.pi / 2) := by
        constructor
        · nlinarith
        · have : Real.pi / 2 * r < 0 := by
            have : r < 0 := lt_of_le_of_lt hr_le (neg_lt_zero.mpr hrm_pos)
            nlinarith
          linarith
      have hmem2 : -Real.arctan ((1 - α + kD * α) / (kI * α)) ∈
          Set.Ioo (-(Real.pi / 2)) (Real.pi / 2) :=
        ⟨neg_lt_neg (Real.arctan_lt_pi_div_two _),
         lt_trans (neg_lt_zero.mpr (Real.arctan_pos.mpr hb_pos)) hpi2⟩
      have htan : Real.tan (Real.pi / 2 * r) ≤ -((1 - α + kD * α) / (kI * α)) := by
        have hmon := Real.strictMonoOn_tan.monotoneOn hmem1 hmem2 hθ0
        rw [Real.tan_neg, Real.tan_arctan] at hmon
        exact hmon
      have huI : pidTanTerm kI α r ≤ -(1 - α + kD * α) := by
        unfold pidTanTerm
        have hkα : 0 < kI * α := mul_pos hkI hα0
        have h1 : kI * α * Real.tan (Real.pi / 2 * r) ≤ -(1 - α + kD * α) := by
          have := mul_le_mul_of_nonneg_left htan (le_of_lt hkα)
          have hcancel : kI * α * -((1 - α + kD * α) / (kI * α)) = -(1 - α + kD * α) := by
            field_simp [ne_of_gt hkα]
          linarith
        linarith
      have huD_hi : uD ≤ kD * α := (abs_le.mp huD).2
      linarith
  · constructor
    · unfold pidSmoothUpperThresh
      have hpi : 0 < Real.pi := Real.pi_pos
      have harg : (1 + (7 / 20 : ℝ)) / (3 / 4 : ℝ) = (9 / 5 : ℝ) := by norm_num
      rw [harg]
      -- Prove `arctan (9/5) < 3π/8` via `tan (3π/8) = √2 + 1 > 9/5`
      have h38_mem : 3 * Real.pi / 8 ∈ Set.Ioo (-(Real.pi / 2)) (Real.pi / 2) := by
        constructor <;> linarith
      have hcos_pos : 0 < Real.cos (3 * Real.pi / 8) :=
        Real.cos_pos_of_mem_Ioo h38_mem
      have hsin_pos : 0 < Real.sin (3 * Real.pi / 8) :=
        Real.sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)
      have h2x : 2 * (3 * Real.pi / 8) = Real.pi - Real.pi / 4 := by ring
      have hsin2 : Real.sin (2 * (3 * Real.pi / 8)) = Real.sqrt 2 / 2 := by
        rw [h2x, Real.sin_pi_sub, Real.sin_pi_div_four]
      have hcos2 : Real.cos (2 * (3 * Real.pi / 8)) = -(Real.sqrt 2 / 2) := by
        rw [h2x, Real.cos_pi_sub, Real.cos_pi_div_four]
      have htan38 : Real.tan (3 * Real.pi / 8) = Real.sqrt 2 + 1 := by
        have hsin2_eq : Real.sin (2 * (3 * Real.pi / 8)) =
            2 * Real.sin (3 * Real.pi / 8) * Real.cos (3 * Real.pi / 8) :=
          Real.sin_two_mul _
        have hcos2_eq : Real.cos (2 * (3 * Real.pi / 8)) =
            1 - 2 * (Real.sin (3 * Real.pi / 8)) ^ 2 := by
          rw [Real.cos_two_mul, Real.cos_sq']; ring
        have htan_id : Real.tan (3 * Real.pi / 8) =
            (1 - Real.cos (2 * (3 * Real.pi / 8))) / Real.sin (2 * (3 * Real.pi / 8)) := by
          rw [Real.tan_eq_sin_div_cos, hsin2_eq, hcos2_eq]
          field_simp [ne_of_gt hsin_pos, ne_of_gt hcos_pos]
          ring
        rw [htan_id, hcos2, hsin2]
        have hsq2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
        have hs2_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
        field_simp [ne_of_gt hs2_pos]
        nlinarith
      have hsq2_gt : (7 / 5 : ℝ) < Real.sqrt 2 := by
        have : (7 / 5 : ℝ) ^ 2 < 2 := by norm_num
        nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2), Real.sqrt_nonneg 2]
      have h95_lt : (9 / 5 : ℝ) < Real.tan (3 * Real.pi / 8) := by linarith
      have harctan_lt : Real.arctan (9 / 5) < 3 * Real.pi / 8 := by
        have hmem_a : Real.arctan (9 / 5) ∈ Set.Ioo (-(Real.pi / 2)) (Real.pi / 2) :=
          ⟨Real.neg_pi_div_two_lt_arctan _, Real.arctan_lt_pi_div_two _⟩
        by_contra hge
        push Not at hge
        have hmon := Real.strictMonoOn_tan.monotoneOn h38_mem hmem_a hge
        rw [Real.tan_arctan] at hmon
        linarith
      have hmul := mul_lt_mul_of_pos_left harctan_lt (div_pos (by norm_num : (0 : ℝ) < 2) hpi)
      have heq : (2 / Real.pi) * (3 * Real.pi / 8) = (3 / 4 : ℝ) := by
        field_simp [ne_of_gt hpi]
        ring
      linarith
    · refine ⟨by norm_num, ?_⟩
      unfold pidSmoothLowerThresh
      have hpi : 0 < Real.pi := Real.pi_pos
      have harg_lo : (1 - (1 / 20 : ℝ) + (7 / 20) * (1 / 20)) / ((3 / 4) * (1 / 20)) =
          (129 / 5 : ℝ) := by norm_num
      rw [harg_lo]
      let θ : ℝ := Real.pi / 128
      have hhalf : ∀ x : ℝ, 0 < x → x < Real.pi / 4 →
          0 < Real.tan x ∧ 2 * Real.tan x < Real.tan (2 * x) := by
        intro x hx0 hx4
        have hsin_pos : 0 < Real.sin x :=
          Real.sin_pos_of_pos_of_lt_pi hx0 (by linarith)
        have hcos_pos : 0 < Real.cos x :=
          Real.cos_pos_of_mem_Ioo ⟨by linarith, by linarith⟩
        have hcos2_pos : 0 < Real.cos (2 * x) :=
          Real.cos_pos_of_mem_Ioo ⟨by linarith, by linarith⟩
        have htan_pos : 0 < Real.tan x := by
          rw [Real.tan_eq_sin_div_cos]; exact div_pos hsin_pos hcos_pos
        refine ⟨htan_pos, ?_⟩
        rw [Real.tan_eq_sin_div_cos, Real.tan_eq_sin_div_cos, lt_div_iff₀ hcos2_pos,
          Real.sin_two_mul, Real.cos_two_mul]
        have hcos2 : 2 * Real.cos x ^ 2 - 1 = Real.cos x ^ 2 - Real.sin x ^ 2 := by
          linarith [Real.sin_sq_add_cos_sq x]
        rw [hcos2]
        have hmul_eq : 2 * (Real.sin x / Real.cos x) * (Real.cos x ^ 2 - Real.sin x ^ 2) =
            2 * Real.sin x * Real.cos x - 2 * Real.sin x ^ 3 / Real.cos x := by
          field_simp [ne_of_gt hcos_pos]
        have hcube : 0 < 2 * Real.sin x ^ 3 / Real.cos x :=
          div_pos (by positivity) hcos_pos
        linarith
      have ht8 : Real.tan (Real.pi / 8) < (1 / 2 : ℝ) := by
        have h := (hhalf (Real.pi / 8) (by linarith) (by linarith)).2
        have h2 : 2 * (Real.pi / 8) = Real.pi / 4 := by ring
        rw [h2, Real.tan_pi_div_four] at h
        linarith
      have ht16 : Real.tan (Real.pi / 16) < (1 / 4 : ℝ) := by
        have h := (hhalf (Real.pi / 16) (by linarith) (by linarith)).2
        have h2 : 2 * (Real.pi / 16) = Real.pi / 8 := by ring
        rw [h2] at h; linarith
      have ht32 : Real.tan (Real.pi / 32) < (1 / 8 : ℝ) := by
        have h := (hhalf (Real.pi / 32) (by linarith) (by linarith)).2
        have h2 : 2 * (Real.pi / 32) = Real.pi / 16 := by ring
        rw [h2] at h; linarith
      have ht64 : Real.tan (Real.pi / 64) < (1 / 16 : ℝ) := by
        have h := (hhalf (Real.pi / 64) (by linarith) (by linarith)).2
        have h2 : 2 * (Real.pi / 64) = Real.pi / 32 := by ring
        rw [h2] at h; linarith
      have ht128_pos : 0 < Real.tan θ :=
        (hhalf θ (by dsimp only [θ]; linarith) (by dsimp only [θ]; linarith)).1
      have ht128 : Real.tan θ < (1 / 32 : ℝ) := by
        have h := (hhalf θ (by dsimp only [θ]; linarith) (by dsimp only [θ]; linarith)).2
        have h2 : 2 * θ = Real.pi / 64 := by dsimp only [θ]; ring
        rw [h2] at h; linarith
      have h63_mem : 63 * Real.pi / 128 ∈ Set.Ioo (-(Real.pi / 2)) (Real.pi / 2) := by
        constructor <;> linarith
      have h63_eq : 63 * Real.pi / 128 = Real.pi / 2 - θ := by dsimp only [θ]; ring
      have htan63 : Real.tan (63 * Real.pi / 128) = (Real.tan θ)⁻¹ := by
        rw [h63_eq, Real.tan_eq_sin_div_cos, Real.sin_pi_div_two_sub, Real.cos_pi_div_two_sub,
          Real.tan_eq_sin_div_cos, inv_div]
      have htan_gt : (129 / 5 : ℝ) < Real.tan (63 * Real.pi / 128) := by
        rw [htan63, ← one_div, lt_div_iff₀ ht128_pos]
        linarith
      have harctan_lt : Real.arctan (129 / 5) < 63 * Real.pi / 128 := by
        have hmem_a : Real.arctan (129 / 5) ∈ Set.Ioo (-(Real.pi / 2)) (Real.pi / 2) :=
          ⟨Real.neg_pi_div_two_lt_arctan _, Real.arctan_lt_pi_div_two _⟩
        by_contra hge
        push Not at hge
        have hmon := Real.strictMonoOn_tan.monotoneOn h63_mem hmem_a hge
        rw [Real.tan_arctan] at hmon
        linarith
      have hmul := mul_lt_mul_of_pos_left harctan_lt (div_pos (by norm_num : (0 : ℝ) < 2) hpi)
      have heq : (2 / Real.pi) * (63 * Real.pi / 128) = (63 / 64 : ℝ) := by
        field_simp [ne_of_gt hpi]
        ring
      linarith

theorem thm_f1_2_conformal_pid_finite_horizon_telescoping {B : ℕ} (hB : 1 ≤ B)
    (cSat t0 α rPos rNeg : ℝ)
    (hc : 0 < cSat) (ht0 : 0 < t0) (hα0 : 0 < α) (hα1 : α < 1)
    (hrPos : 0 < rPos) (hrNeg : 0 < rNeg)
    (e : ℕ → Fin B → ℝ)
    (he0 : ∀ m i, 0 ≤ e m i) (he1 : ∀ m i, e m i ≤ 1)
    (hSatUp : ∀ m : ℕ, rPos * pidHorizon cSat ((m * B : ℕ) + t0) ≤ batchExcess α e m →
      ∀ i : Fin B, e m i = 0)
    (hSatLo : ∀ m : ℕ, batchExcess α e m ≤ -(rNeg * pidHorizon cSat ((m * B : ℕ) + t0)) →
      ∀ i : Fin B, e m i = 1) :
    (∀ M : ℕ, (∑ m ∈ Finset.range M, ∑ i : Fin B, e m i) - ((M * B : ℕ) : ℝ) * α =
      batchExcess α e M) ∧
    (∀ m : ℕ,
      -(rNeg * pidHorizon cSat ((m * B : ℕ) + t0) + (B : ℝ) * α) ≤ batchExcess α e m ∧
      batchExcess α e m ≤ rPos * pidHorizon cSat ((m * B : ℕ) + t0) + (B : ℝ) * (1 - α)) ∧
    (∀ M : ℕ, 1 ≤ M →
      |(∑ m ∈ Finset.range M, ∑ i : Fin B, e m i) / ((M * B : ℕ) : ℝ) - α| ≤
        max rPos rNeg * cSat * (1 + t0 / ((M * B : ℕ) : ℝ)) /
            Real.log (((M * B : ℕ) : ℝ) + t0 + 1) +
          max α (1 - α) / (M : ℝ)) := by
  have htele : ∀ M : ℕ,
      (∑ m ∈ Finset.range M, ∑ i : Fin B, e m i) - ((M * B : ℕ) : ℝ) * α =
        batchExcess α e M := by
    intro M
    induction M with
    | zero => simp [batchExcess]
    | succ m ih =>
        rw [Finset.sum_range_succ, batchExcess, ← ih]
        push_cast
        ring
  have hinv : ∀ m : ℕ,
      -(rNeg * pidHorizon cSat ((m * B : ℕ) + t0) + (B : ℝ) * α) ≤ batchExcess α e m ∧
      batchExcess α e m ≤ rPos * pidHorizon cSat ((m * B : ℕ) + t0) + (B : ℝ) * (1 - α) := by
    intro m
    induction m with
    | zero =>
        have h0_pos : 0 < pidHorizon cSat ((0 * B : ℕ) + t0) :=
          pidHorizon_pos hc (by simp [ht0])
        have hBpos : (0 : ℝ) < (B : ℝ) := by exact_mod_cast hB
        simp only [batchExcess]
        constructor <;> nlinarith
    | succ m ih =>
        have hBpos : (0 : ℝ) < (B : ℝ) := by exact_mod_cast hB
        have hstep_le : ((m * B : ℕ) : ℝ) + t0 ≤ (((m + 1) * B : ℕ) : ℝ) + t0 := by
          have : m * B ≤ (m + 1) * B := Nat.mul_le_mul_right B (Nat.le_succ m)
          have : ((m * B : ℕ) : ℝ) ≤ (((m + 1) * B : ℕ) : ℝ) := by exact_mod_cast this
          linarith
        have hx_pos : 0 < ((m * B : ℕ) : ℝ) + t0 := by positivity
        have hh_mono : pidHorizon cSat ((m * B : ℕ) + t0) ≤
            pidHorizon cSat (((m + 1) * B : ℕ) + t0) :=
          pidHorizon_mono hc hx_pos hstep_le
        have hsum_lo : 0 ≤ ∑ i : Fin B, e m i :=
          Finset.sum_nonneg fun i _ => he0 m i
        have hsum_hi : ∑ i : Fin B, e m i ≤ (B : ℝ) := by
          calc ∑ i : Fin B, e m i ≤ ∑ _i : Fin B, (1 : ℝ) :=
                Finset.sum_le_sum fun i _ => he1 m i
            _ = (B : ℝ) := by simp
        have hNext_pos : 0 < pidHorizon cSat (((m + 1) * B : ℕ) + t0) :=
          pidHorizon_pos hc (by positivity)
        rw [batchExcess]
        constructor
        · by_cases hlo : batchExcess α e m ≤ -(rNeg * pidHorizon cSat ((m * B : ℕ) + t0))
          · have hall1 : ∑ i : Fin B, e m i = (B : ℝ) := by
              have : ∀ i : Fin B, e m i = 1 := hSatLo m hlo
              simp [this]
            rw [hall1]
            nlinarith [ih.1]
          · push Not at hlo
            nlinarith
        · by_cases hhi : rPos * pidHorizon cSat ((m * B : ℕ) + t0) ≤ batchExcess α e m
          · have hall0 : ∑ i : Fin B, e m i = 0 := by
              have : ∀ i : Fin B, e m i = 0 := hSatUp m hhi
              simp [this]
            rw [hall0]
            nlinarith [ih.2]
          · push Not at hhi
            nlinarith
  refine ⟨htele, hinv, ?_⟩
  intro M hM
  have hMB_nat : 1 ≤ M * B := Nat.mul_le_mul hM hB
  have hMB_pos : (0 : ℝ) < ((M * B : ℕ) : ℝ) := by exact_mod_cast hMB_nat
  have hM_pos : (0 : ℝ) < (M : ℝ) := by exact_mod_cast hM
  have hB_pos : (0 : ℝ) < (B : ℝ) := by exact_mod_cast hB
  have hdiff : (∑ m ∈ Finset.range M, ∑ i : Fin B, e m i) / ((M * B : ℕ) : ℝ) - α =
      batchExcess α e M / ((M * B : ℕ) : ℝ) := by
    rw [← htele M]
    field_simp [ne_of_gt hMB_pos]
  rw [hdiff, abs_div, abs_of_pos hMB_pos]
  have hH_pos : 0 < pidHorizon cSat (((M * B : ℕ) : ℝ) + t0) :=
    pidHorizon_pos hc (by linarith)
  have hE_abs : |batchExcess α e M| ≤
      max rPos rNeg * pidHorizon cSat (((M * B : ℕ) : ℝ) + t0) +
        (B : ℝ) * max α (1 - α) := by
    rw [abs_le]
    have ⟨hlo, hhi⟩ := hinv M
    have hr1 : rPos ≤ max rPos rNeg := le_max_left _ _
    have hr2 : rNeg ≤ max rPos rNeg := le_max_right _ _
    have ha1 : α ≤ max α (1 - α) := le_max_left _ _
    have ha2 : 1 - α ≤ max α (1 - α) := le_max_right _ _
    constructor <;> nlinarith
  have hdiv := div_le_div_of_nonneg_right hE_abs (le_of_lt hMB_pos)
  have hlog_pos : 0 < Real.log (((M * B : ℕ) : ℝ) + t0 + 1) :=
    log_one_add_pos (by linarith)
  have hrewrite :
      (max rPos rNeg * pidHorizon cSat (((M * B : ℕ) : ℝ) + t0) + (B : ℝ) * max α (1 - α)) /
          ((M * B : ℕ) : ℝ) =
      max rPos rNeg * cSat * (1 + t0 / ((M * B : ℕ) : ℝ)) /
          Real.log (((M * B : ℕ) : ℝ) + t0 + 1) +
        max α (1 - α) / (M : ℝ) := by
    unfold pidHorizon
    have hMB_eq : ((M * B : ℕ) : ℝ) = (M : ℝ) * (B : ℝ) := by push_cast; rfl
    rw [hMB_eq]
    field_simp [ne_of_gt hM_pos, ne_of_gt hB_pos, ne_of_gt hlog_pos]
  linarith

theorem thm_f1_3_batch_lag_pid_t0_stability_and_negctrl :
    (∀ {B : ℕ} (s q : Fin B → ℝ) (q0 : ℝ),
      (∀ i, q0 ≤ q i) →
      (∑ i : Fin B, missInd (s i) (q i)) ≤ (∑ i : Fin B, missInd (s i) q0) ∧
      ((∃ i : Fin B, q0 < s i ∧ s i ≤ q i) →
        (∑ i : Fin B, missInd (s i) (q i)) < (∑ i : Fin B, missInd (s i) q0))) ∧
    (∀ (B : ℕ) (cSat t0Cfg δ : ℝ), 1 ≤ B → 0 < cSat → 0 < δ →
      let t0 := guardedPidT0 t0Cfg B
      (40 : ℝ) ≤ t0 ∧ 2 * (B : ℝ) ≤ t0 ∧
      (B : ℝ) / ((B : ℝ) + t0) ≤ (1 / 3 : ℝ) ∧
      pidHorizon cSat (3 * (B : ℝ)) ≤ pidHorizon cSat ((B : ℝ) + t0) ∧
      batchOneRatio cSat (B : ℝ) t0 δ ≤ δ * Real.log (3 * (B : ℝ) + 1) / (3 * cSat)) ∧
    (∀ (B : ℕ) (cSat t0 α rPos rNeg E : ℝ),
      1 ≤ B → 0 < cSat → 0 < t0 → 0 < rPos → 0 < rNeg →
      (B : ℝ) * max α (1 - α) < (rPos + rNeg) * pidHorizon cSat ((B : ℝ) + t0) →
      ∀ m : ℕ, 1 ≤ m →
      (E ≤ -(rNeg * pidHorizon cSat ((m * B : ℕ) + t0)) →
        E + (B : ℝ) * (1 - α) < rPos * pidHorizon cSat (((m + 1) * B : ℕ) + t0)) ∧
      (rPos * pidHorizon cSat ((m * B : ℕ) + t0) ≤ E →
        -(rNeg * pidHorizon cSat (((m + 1) * B : ℕ) + t0)) < E - (B : ℝ) * α)) ∧
    ((99 / 100 : ℝ) < batchOneRatio (3 / 10) 32 40 (4 / 25) ∧
      batchOneRatio (3 / 10) 32 (guardedPidT0 40 32) (4 / 25) < (99 / 100 : ℝ)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro B s q q0 hq
    have hpt : ∀ i : Fin B, missInd (s i) (q i) ≤ missInd (s i) q0 := by
      intro i
      unfold missInd
      have hqi := hq i
      split_ifs <;> linarith
    refine ⟨Finset.sum_le_sum fun i _ => hpt i, ?_⟩
    rintro ⟨i0, hi0_gt, hi0_le⟩
    refine Finset.sum_lt_sum (fun i _ => hpt i) ⟨i0, Finset.mem_univ i0, ?_⟩
    unfold missInd
    simp [not_lt.mpr hi0_le, hi0_gt]
  · intro B cSat t0Cfg δ hB hc hδ
    dsimp only
    have hBpos : (0 : ℝ) < (B : ℝ) := by exact_mod_cast hB
    have h40 : (40 : ℝ) ≤ guardedPidT0 t0Cfg B :=
      le_trans (le_max_left _ _) (le_max_right _ _)
    have h2B : 2 * (B : ℝ) ≤ guardedPidT0 t0Cfg B :=
      le_trans (le_max_right _ _) (le_max_right _ _)
    have h3B : 3 * (B : ℝ) ≤ (B : ℝ) + guardedPidT0 t0Cfg B := by linarith
    have hfrac : (B : ℝ) / ((B : ℝ) + guardedPidT0 t0Cfg B) ≤ (1 / 3 : ℝ) := by
      rw [div_le_div_iff₀ (by linarith) (by norm_num)]
      linarith
    have hh : pidHorizon cSat (3 * (B : ℝ)) ≤ pidHorizon cSat ((B : ℝ) + guardedPidT0 t0Cfg B) :=
      pidHorizon_mono hc (by linarith) h3B
    have h3pos : 0 < pidHorizon cSat (3 * (B : ℝ)) := pidHorizon_pos hc (by linarith)
    have hr1 : batchOneRatio cSat (B : ℝ) (guardedPidT0 t0Cfg B) δ ≤
        δ * Real.log (3 * (B : ℝ) + 1) / (3 * cSat) := by
      unfold batchOneRatio
      have hdiv := div_le_div_of_nonneg_left (mul_nonneg (le_of_lt hBpos) (le_of_lt hδ)) h3pos hh
      have heq : (B : ℝ) * δ / pidHorizon cSat (3 * (B : ℝ)) =
          δ * Real.log (3 * (B : ℝ) + 1) / (3 * cSat) := by
        unfold pidHorizon
        have hlog : 0 < Real.log (3 * (B : ℝ) + 1) := log_one_add_pos (by linarith)
        field_simp [ne_of_gt hBpos, ne_of_gt hc, ne_of_gt hlog]
      linarith
    exact ⟨h40, h2B, hfrac, hh, hr1⟩
  · intro B cSat t0 α rPos rNeg E hB hc ht0 hrPos hrNeg hgap m hm
    have hBpos : (0 : ℝ) < (B : ℝ) := by exact_mod_cast hB
    have hm1 : (B : ℝ) ≤ ((m * B : ℕ) : ℝ) := by
      have : 1 * B ≤ m * B := Nat.mul_le_mul_right B hm
      simpa using (show ((1 * B : ℕ) : ℝ) ≤ ((m * B : ℕ) : ℝ) by exact_mod_cast this)
    have hm2 : ((m * B : ℕ) : ℝ) ≤ (((m + 1) * B : ℕ) : ℝ) := by
      have : m * B ≤ (m + 1) * B := Nat.mul_le_mul_right B (Nat.le_succ m)
      exact_mod_cast this
    have hh1 : pidHorizon cSat ((B : ℝ) + t0) ≤ pidHorizon cSat (((m * B : ℕ) : ℝ) + t0) :=
      pidHorizon_mono hc (by linarith) (by linarith)
    have hh2 : pidHorizon cSat (((m * B : ℕ) : ℝ) + t0) ≤
        pidHorizon cSat ((((m + 1) * B : ℕ) : ℝ) + t0) :=
      pidHorizon_mono hc (by linarith) (by linarith)
    have hmax1 : α ≤ max α (1 - α) := le_max_left _ _
    have hmax2 : 1 - α ≤ max α (1 - α) := le_max_right _ _
    constructor
    · intro hE; nlinarith
    · intro hE; nlinarith
  · -- Concrete `B = 32` negative-control witness
    have hexp_lt : Real.exp 1 < (68 / 25 : ℝ) := by
      linarith [Real.exp_one_lt_d9]
    have hexp_gt : (27 / 10 : ℝ) < Real.exp 1 := by
      linarith [Real.exp_one_gt_d9]
    have hlog73 : (17 / 4 : ℝ) < Real.log 73 := by
      rw [Real.lt_log_iff_exp_lt (by norm_num : (0 : ℝ) < 73)]
      have hpow4 : (Real.exp (17 / 4)) ^ 4 = (Real.exp 1) ^ 17 := by
        rw [← Real.exp_nat_mul, ← Real.exp_nat_mul]
        congr 1; norm_num
      have hlt17 : (Real.exp 1) ^ 17 < (68 / 25 : ℝ) ^ 17 :=
        pow_lt_pow_left₀ hexp_lt (le_of_lt (Real.exp_pos 1)) (by norm_num)
      have hnum : (68 / 25 : ℝ) ^ 17 < (73 : ℝ) ^ 4 := by norm_num
      have hpow4_lt : (Real.exp (17 / 4)) ^ 4 < (73 : ℝ) ^ 4 := by linarith
      by_contra hge
      push Not at hge
      have := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 73) hge 4
      linarith
    have hlog97 : Real.log 97 < (5 : ℝ) := by
      rw [Real.log_lt_iff_lt_exp (by norm_num : (0 : ℝ) < 97)]
      have hexp5 : Real.exp 5 = (Real.exp 1) ^ 5 := by
        rw [← Real.exp_nat_mul]; norm_num
      have hgt5 : (27 / 10 : ℝ) ^ 5 < (Real.exp 1) ^ 5 :=
        pow_lt_pow_left₀ hexp_gt (by norm_num) (by norm_num)
      have hnum : (97 : ℝ) < (27 / 10 : ℝ) ^ 5 := by norm_num
      linarith
    constructor
    · unfold batchOneRatio pidHorizon
      have hsum : (32 : ℝ) + 40 = 72 := by norm_num
      have hsum1 : (72 : ℝ) + 1 = 73 := by norm_num
      rw [hsum, hsum1]
      have hlog_pos : 0 < Real.log 73 := Real.log_pos (by norm_num)
      have heq : (32 : ℝ) * (4 / 25) / ((3 / 10) * 72 / Real.log 73) =
          (32 / 135 : ℝ) * Real.log 73 := by
        field_simp [ne_of_gt hlog_pos]
        ring
      rw [heq]
      linarith
    · unfold batchOneRatio pidHorizon guardedPidT0
      have ht0_eq : max (40 : ℝ) (max 40 (2 * ((32 : ℕ) : ℝ))) = 64 := by norm_num
      rw [ht0_eq]
      have hsum : (32 : ℝ) + 64 = 96 := by norm_num
      have hsum1 : (96 : ℝ) + 1 = 97 := by norm_num
      rw [hsum, hsum1]
      have hlog_pos : 0 < Real.log 97 := Real.log_pos (by norm_num)
      have heq : (32 : ℝ) * (4 / 25) / ((3 / 10) * 96 / Real.log 97) =
          (8 / 45 : ℝ) * Real.log 97 := by
        field_simp [ne_of_gt hlog_pos]
        ring
      rw [heq]
      linarith

theorem thm_f1_4_aci_delayed_telescoping_and_dtaci_hedge_invariants :
    (∀ {B : ℕ} (_hB : 1 ≤ B) (α γ α0 : ℝ) (e : ℕ → Fin B → ℝ),
      0 < α → α < 1 → 0 < γ → 0 ≤ α0 → α0 ≤ 1 →
      (∀ m i, 0 ≤ e m i) → (∀ m i, e m i ≤ 1) →
      (∀ m, batchAciLevel α γ α0 e m ≤ 0 → ∀ i, e m i = 0) →
      (∀ m, 1 ≤ batchAciLevel α γ α0 e m → ∀ i, e m i = 1) →
      (∀ m : ℕ, -(γ * (B : ℝ) * (1 - α)) ≤ batchAciLevel α γ α0 e m ∧
        batchAciLevel α γ α0 e m ≤ 1 + γ * (B : ℝ) * α) ∧
      (∀ M : ℕ, 1 ≤ M →
        |(∑ m ∈ Finset.range M, ∑ i : Fin B, e m i) / ((M * B : ℕ) : ℝ) - α| ≤
          (1 + γ * (B : ℝ) * max α (1 - α)) / (γ * ((M * B : ℕ) : ℝ)))) ∧
    (∀ (τ T : ℕ) (α γ α0 : ℝ) (e : ℕ → ℝ),
      τ ≤ T →
      delayedAciLevel τ α γ α0 e T - α0 =
        γ * ∑ s ∈ Finset.range (T - τ), (α - e s)) ∧
    (∀ {K : ℕ} (_hK : 1 ≤ K) (w ℓ a : Fin K → ℝ) (η σ c aMin aMax : ℝ),
      (∀ k, 0 ≤ w k) → (∑ k : Fin K, w k = 1) →
      0 < σ → σ < 1 → (∀ k, aMin ≤ a k ∧ a k ≤ aMax) →
      (∑ k : Fin K, dtaciFixedShare w ℓ η σ c k = 1) ∧
      (∀ k : Fin K, σ / (K : ℝ) ≤ dtaciFixedShare w ℓ η σ c k) ∧
      (aMin ≤ ∑ k : Fin K, dtaciFixedShare w ℓ η σ c k * a k ∧
        ∑ k : Fin K, dtaciFixedShare w ℓ η σ c k * a k ≤ aMax)) ∧
    (∀ α β a : ℝ, 0 < α → α < 1 →
      0 ≤ pinballLoss α (β - a) ∧ (pinballLoss α (β - a) = 0 ↔ a = β)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro B hB α γ α0 e hα0 hα1 hγ h0lo h0hi he0 he1 hSatLo hSatHi
    have hBpos : (0 : ℝ) < (B : ℝ) := by exact_mod_cast hB
    have htele : ∀ M : ℕ,
        batchAciLevel α γ α0 e M - α0 =
          γ * (((M * B : ℕ) : ℝ) * α - ∑ m ∈ Finset.range M, ∑ i : Fin B, e m i) := by
      intro M
      induction M with
      | zero => simp [batchAciLevel]
      | succ m ih =>
          rw [batchAciLevel, Finset.sum_range_succ]
          have hsum_sub : (∑ i : Fin B, (α - e m i)) = (B : ℝ) * α - ∑ i : Fin B, e m i := by
            rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
              nsmul_eq_mul]
          rw [hsum_sub]
          push_cast at ih ⊢
          linarith
    have hγB : 0 < γ * (B : ℝ) := mul_pos hγ hBpos
    have hbnd : ∀ m : ℕ,
        -(γ * (B : ℝ) * (1 - α)) ≤ batchAciLevel α γ α0 e m ∧
        batchAciLevel α γ α0 e m ≤ 1 + γ * (B : ℝ) * α := by
      intro m
      induction m with
      | zero =>
          simp only [batchAciLevel]
          constructor <;> nlinarith
      | succ m ih =>
          rw [batchAciLevel]
          have hsum_sub : (∑ i : Fin B, (α - e m i)) = (B : ℝ) * α - ∑ i : Fin B, e m i := by
            rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
              nsmul_eq_mul]
          have hsum_lo : 0 ≤ ∑ i : Fin B, e m i := Finset.sum_nonneg fun i _ => he0 m i
          have hsum_hi : ∑ i : Fin B, e m i ≤ (B : ℝ) := by
            calc ∑ i : Fin B, e m i ≤ ∑ _i : Fin B, (1 : ℝ) :=
                  Finset.sum_le_sum fun i _ => he1 m i
              _ = (B : ℝ) := by simp
          rw [hsum_sub]
          by_cases hle0 : batchAciLevel α γ α0 e m ≤ 0
          · have hall0 : ∑ i : Fin B, e m i = 0 := by simp [hSatLo m hle0]
            rw [hall0]
            constructor <;> nlinarith [ih.1, ih.2]
          · push Not at hle0
            by_cases hge1 : 1 ≤ batchAciLevel α γ α0 e m
            · have hall1 : ∑ i : Fin B, e m i = (B : ℝ) := by simp [hSatHi m hge1]
              rw [hall1]
              constructor <;> nlinarith [ih.1, ih.2]
            · push Not at hge1
              constructor <;> nlinarith
    refine ⟨hbnd, ?_⟩
    intro M hM
    have hMB_pos : (0 : ℝ) < ((M * B : ℕ) : ℝ) := by exact_mod_cast Nat.mul_le_mul hM hB
    have hγMB : 0 < γ * ((M * B : ℕ) : ℝ) := mul_pos hγ hMB_pos
    have hdiff : (∑ m ∈ Finset.range M, ∑ i : Fin B, e m i) / ((M * B : ℕ) : ℝ) - α =
        (α0 - batchAciLevel α γ α0 e M) / (γ * ((M * B : ℕ) : ℝ)) := by
      have ht := htele M
      field_simp [ne_of_gt hMB_pos, ne_of_gt hγ]
      linarith
    rw [hdiff, abs_div, abs_of_pos hγMB]
    refine div_le_div_of_nonneg_right ?_ (le_of_lt hγMB)
    rw [abs_le]
    have ⟨hlo, hhi⟩ := hbnd M
    have ha1 : α ≤ max α (1 - α) := le_max_left _ _
    have ha2 : 1 - α ≤ max α (1 - α) := le_max_right _ _
    constructor <;> nlinarith
  · intro τ T α γ α0 e hτT
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hτT
    rw [Nat.add_sub_cancel_left]
    have hbase : ∀ t : ℕ, t ≤ τ → delayedAciLevel τ α γ α0 e t = α0 := by
      intro t ht
      induction t with
      | zero => rfl
      | succ s ih =>
          have hnot : ¬ (τ ≤ s) := by omega
          simp [delayedAciLevel, hnot, ih (by omega)]
    clear hτT
    induction k with
    | zero =>
        simp [hbase τ (le_refl τ)]
    | succ j ih =>
        have heq : τ + (j + 1) = (τ + j) + 1 := by omega
        have hle : τ ≤ τ + j := by omega
        rw [heq, delayedAciLevel]
        simp only [hle, ↓reduceIte, Nat.add_sub_cancel_left, Finset.sum_range_succ, mul_add]
        linarith
  · intro K hK w ℓ a η σ c aMin aMax hw_nn hw_sum hσ0 hσ1 ha
    have hKpos : (0 : ℝ) < (K : ℝ) := by exact_mod_cast hK
    let unnorm : Fin K → ℝ := fun j => w j * Real.exp (-η * (ℓ j - c))
    let Z : ℝ := ∑ j : Fin K, unnorm j
    have hun_nn : ∀ j : Fin K, 0 ≤ unnorm j := fun j =>
      mul_nonneg (hw_nn j) (le_of_lt (Real.exp_pos _))
    have hZ_pos : 0 < Z := by
      have hex : ∃ j : Fin K, 0 < w j := by
        by_contra hall
        push Not at hall
        have h0 : ∑ j : Fin K, w j = 0 :=
          Finset.sum_eq_zero fun j _ => le_antisymm (hall j) (hw_nn j)
        linarith
      rcases hex with ⟨j0, hj0⟩
      have hterm : 0 < unnorm j0 := mul_pos hj0 (Real.exp_pos _)
      exact lt_of_lt_of_le hterm (Finset.single_le_sum (fun j _ => hun_nn j) (Finset.mem_univ j0))
    have hfs_sum : ∑ k : Fin K, dtaciFixedShare w ℓ η σ c k = 1 := by
      unfold dtaciFixedShare
      dsimp only
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_div]
      have hdiv1 : (∑ k : Fin K, w k * Real.exp (-η * (ℓ k - c))) /
          (∑ j : Fin K, w j * Real.exp (-η * (ℓ j - c))) = 1 :=
        div_self (ne_of_gt hZ_pos)
      rw [hdiv1, mul_one, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [ne_of_gt hKpos]
      ring
    have hfs_ge : ∀ k : Fin K, σ / (K : ℝ) ≤ dtaciFixedShare w ℓ η σ c k := by
      intro k
      unfold dtaciFixedShare
      dsimp only
      have h1 : 0 ≤ (1 - σ) * (unnorm k / Z) :=
        mul_nonneg (by linarith) (div_nonneg (hun_nn k) (le_of_lt hZ_pos))
      linarith
    have hfs_nn : ∀ k : Fin K, 0 ≤ dtaciFixedShare w ℓ η σ c k := fun k =>
      le_trans (div_nonneg (le_of_lt hσ0) (le_of_lt hKpos)) (hfs_ge k)
    refine ⟨hfs_sum, hfs_ge, ?_, ?_⟩
    · calc aMin = (∑ k : Fin K, dtaciFixedShare w ℓ η σ c k) * aMin := by rw [hfs_sum, one_mul]
        _ = ∑ k : Fin K, dtaciFixedShare w ℓ η σ c k * aMin := Finset.sum_mul ..
        _ ≤ ∑ k : Fin K, dtaciFixedShare w ℓ η σ c k * a k :=
            Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (ha k).1 (hfs_nn k)
    · calc ∑ k : Fin K, dtaciFixedShare w ℓ η σ c k * a k
          ≤ ∑ k : Fin K, dtaciFixedShare w ℓ η σ c k * aMax :=
            Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (ha k).2 (hfs_nn k)
        _ = (∑ k : Fin K, dtaciFixedShare w ℓ η σ c k) * aMax := (Finset.sum_mul ..).symm
        _ = aMax := by rw [hfs_sum, one_mul]
  · intro α β a hα0 hα1
    unfold pinballLoss
    constructor
    · split_ifs with h
      · exact mul_nonneg (le_of_lt hα0) h
      · push Not at h; nlinarith
    · constructor
      · intro h0
        split_ifs at h0 with h
        · have : β - a = 0 := by nlinarith
          linarith
        · push Not at h
          nlinarith
      · intro heq; subst heq; simp

/-! ### Family 2 Proofs (`F2.1` – `F2.3`) -/

private lemma pinballLoss_eq_abs_form (τ r : ℝ) :
    pinballLoss τ r = (1 / 2 : ℝ) * |r| + (τ - 1 / 2) * r := by
  unfold pinballLoss
  split_ifs with h
  · rw [abs_of_nonneg h]; ring
  · push Not at h; rw [abs_of_neg h]; ring

theorem thm_f2_1_huber_abs_majorizer_and_pinball_envelope (ε : ℝ) (hε : 0 < ε) :
    (∀ r : ℝ, |r| ≤ huberAbs ε r ∧ huberAbs ε r ≤ |r| + ε / 2) ∧
    (∀ τ r : ℝ, pinballLoss τ r ≤ smoothPinball τ ε r ∧
      smoothPinball τ ε r ≤ pinballLoss τ r + ε / 4) ∧
    (∀ r0 : ℝ, huberQuadMaj ε r0 r0 = huberAbs ε r0) ∧
    (∀ r0 r : ℝ, huberAbs ε r ≤ huberQuadMaj ε r0 r) ∧
    (∀ r : ℝ,
      (if ε < r then (1 : ℝ) else 0) ≤ (huberAbsDeriv ε r + 1) / 2 ∧
      (huberAbsDeriv ε r + 1) / 2 ≤ (if -ε ≤ r then (1 : ℝ) else 0)) := by
  have h1 : ∀ r : ℝ, |r| ≤ huberAbs ε r ∧ huberAbs ε r ≤ |r| + ε / 2 := by
    intro r
    unfold huberAbs
    split_ifs with h
    · have hsq : r ^ 2 = |r| ^ 2 := (sq_abs r).symm
      rw [hsq]
      have hlo : 0 ≤ (|r| - ε) ^ 2 / (2 * ε) := div_nonneg (sq_nonneg _) (by linarith)
      have hdiff1 : |r| ^ 2 / (2 * ε) + ε / 2 - |r| = (|r| - ε) ^ 2 / (2 * ε) := by
        field_simp [ne_of_gt hε]; ring
      have hhi : |r| ^ 2 / (2 * ε) ≤ |r| / 2 := by
        have hmul : |r| ^ 2 ≤ ε * |r| := by nlinarith [abs_nonneg r]
        rw [div_le_div_iff₀ (by linarith) (by norm_num)]
        nlinarith
      constructor
      · linarith
      · have : |r| / 2 ≤ |r| := by linarith [abs_nonneg r]
        linarith
    · constructor <;> linarith
  have h2 : ∀ τ r : ℝ, pinballLoss τ r ≤ smoothPinball τ ε r ∧
      smoothPinball τ ε r ≤ pinballLoss τ r + ε / 4 := by
    intro τ r
    rw [pinballLoss_eq_abs_form]
    unfold smoothPinball
    have ⟨ha, hb⟩ := h1 r
    constructor <;> linarith
  have h3 : ∀ r0 : ℝ, huberQuadMaj ε r0 r0 = huberAbs ε r0 := by
    intro r0
    unfold huberQuadMaj
    simp
  have h4 : ∀ r0 r : ℝ, huberAbs ε r ≤ huberQuadMaj ε r0 r := by
    intro r0 r
    unfold huberQuadMaj huberAbs
    by_cases h0 : |r0| ≤ ε
    · simp only [h0, ↓reduceIte, max_eq_right h0]
      have hq : r0 ^ 2 / (2 * ε) + ε / 2 + (r ^ 2 - r0 ^ 2) / (2 * ε) =
          r ^ 2 / (2 * ε) + ε / 2 := by
        field_simp [ne_of_gt hε]; ring
      rw [hq]
      split_ifs with hr
      · exact le_refl _
      · have hsq : r ^ 2 = |r| ^ 2 := (sq_abs r).symm
        rw [hsq]
        have hdiff : |r| ^ 2 / (2 * ε) + ε / 2 - |r| = (|r| - ε) ^ 2 / (2 * ε) := by
          field_simp [ne_of_gt hε]; ring
        have hnn : 0 ≤ (|r| - ε) ^ 2 / (2 * ε) := div_nonneg (sq_nonneg _) (by linarith)
        linarith
    · push Not at h0
      have hr0_pos : 0 < |r0| := lt_trans hε h0
      simp only [not_le.mpr h0, ↓reduceIte, max_eq_left (le_of_lt h0)]
      have hsq0 : r0 ^ 2 = |r0| ^ 2 := (sq_abs r0).symm
      have hq : |r0| + (r ^ 2 - r0 ^ 2) / (2 * |r0|) = (r ^ 2 + |r0| ^ 2) / (2 * |r0|) := by
        rw [hsq0]; field_simp [ne_of_gt hr0_pos]; ring
      rw [hq]
      split_ifs with hr
      · have hdiff : (r ^ 2 + |r0| ^ 2) / (2 * |r0|) - (r ^ 2 / (2 * ε) + ε / 2) =
            (|r0| - ε) * (ε * |r0| - r ^ 2) / (2 * ε * |r0|) := by
          field_simp [ne_of_gt hε, ne_of_gt hr0_pos]; ring
        have hr2 : r ^ 2 ≤ ε ^ 2 := by
          rw [← sq_abs r]
          nlinarith [abs_nonneg r]
        have hnum : 0 ≤ (|r0| - ε) * (ε * |r0| - r ^ 2) :=
          mul_nonneg (by linarith) (by nlinarith)
        have hden : 0 < 2 * ε * |r0| := by positivity
        have hnn : 0 ≤ (|r0| - ε) * (ε * |r0| - r ^ 2) / (2 * ε * |r0|) :=
          div_nonneg hnum (le_of_lt hden)
        linarith
      · have hsq : r ^ 2 = |r| ^ 2 := (sq_abs r).symm
        rw [hsq]
        have hdiff : (|r| ^ 2 + |r0| ^ 2) / (2 * |r0|) - |r| =
            (|r| - |r0|) ^ 2 / (2 * |r0|) := by
          field_simp [ne_of_gt hr0_pos]; ring
        have hnn : 0 ≤ (|r| - |r0|) ^ 2 / (2 * |r0|) := div_nonneg (sq_nonneg _) (by linarith)
        linarith
  have h5 : ∀ r : ℝ,
      (if ε < r then (1 : ℝ) else 0) ≤ (huberAbsDeriv ε r + 1) / 2 ∧
      (huberAbsDeriv ε r + 1) / 2 ≤ (if -ε ≤ r then (1 : ℝ) else 0) := by
    intro r
    unfold huberAbsDeriv
    have hm_pos : 0 < max |r| ε := lt_of_lt_of_le hε (le_max_right _ _)
    have hbd : -1 ≤ r / max |r| ε ∧ r / max |r| ε ≤ 1 := by
      have habs : |r| ≤ max |r| ε := le_max_left _ _
      rw [abs_le] at habs
      constructor
      · rw [le_div_iff₀ hm_pos]; linarith
      · rw [div_le_iff₀ hm_pos]; linarith
    constructor
    · split_ifs with hr
      · have hgt : ε < |r| := by rw [abs_of_pos (lt_trans hε hr)]; exact hr
        rw [max_eq_left (le_of_lt hgt), abs_of_pos (lt_trans hε hr), div_self (by linarith)]
        norm_num
      · linarith
    · split_ifs with hr
      · linarith
      · push Not at hr
        have hneg : r < 0 := by linarith
        have hgt : ε < |r| := by rw [abs_of_neg hneg]; linarith
        rw [max_eq_left (le_of_lt hgt), abs_of_neg hneg]
        have : r / (-r) = -1 := by field_simp [ne_of_lt hneg]
        rw [this]
        norm_num
  exact ⟨h1, h2, h3, h4, h5⟩

theorem thm_f2_2_hunter_lange_mm_strict_descent_and_kkt_coverage {n d : ℕ}
    (Φ : Matrix (Fin n) (Fin d) ℝ) (y : Fin n → ℝ) (lam : Fin d → ℝ) (τ ε : ℝ)
    (hlam : ∀ j : Fin d, 0 < lam j) (hε : 0 < ε) :
    (∀ θ0 : Fin d → ℝ, (mmSystemMatrix Φ y lam ε θ0).PosDef) ∧
    (∀ θ0 θ1 : Fin d → ℝ,
      mmSystemMatrix Φ y lam ε θ0 *ᵥ θ1 = mmSystemRhs Φ y τ ε θ0 →
      let A := mmSystemMatrix Φ y lam ε θ0
      let dθ := θ1 - θ0
      mmSurrogate Φ y lam τ ε θ0 θ0 - mmSurrogate Φ y lam τ ε θ0 θ1 =
        (1 / 2 : ℝ) * dotProduct dθ (A *ᵥ dθ) ∧
      smoothRegPinballObj Φ y lam τ ε θ0 - smoothRegPinballObj Φ y lam τ ε θ1 ≥
        (1 / 2 : ℝ) * dotProduct dθ (A *ᵥ dθ) ∧
      (1 / 2 : ℝ) * dotProduct dθ (A *ᵥ dθ) ≥
        (1 / 2 : ℝ) * ∑ j : Fin d, lam j * (dθ j) ^ 2 ∧
      (θ1 ≠ θ0 → smoothRegPinballObj Φ y lam τ ε θ1 < smoothRegPinballObj Φ y lam τ ε θ0)) ∧
    (∀ θ : Fin d → ℝ,
      exactRegPinballObj Φ y lam τ θ ≤ smoothRegPinballObj Φ y lam τ ε θ ∧
      smoothRegPinballObj Φ y lam τ ε θ ≤
        exactRegPinballObj Φ y lam τ θ + (n : ℝ) * ε / 4) ∧
    (∀ θstar : Fin d → ℝ,
      mmSystemMatrix Φ y lam ε θstar *ᵥ θstar = mmSystemRhs Φ y τ ε θstar →
      let r : Fin n → ℝ := fun i => y i - (Φ *ᵥ θstar) i
      (∀ j : Fin d,
        (∑ i : Fin n, Φ i j * ((1 / 2 : ℝ) * huberAbsDeriv ε (r i) + (τ - 1 / 2))) =
          lam j * θstar j) ∧
      (∀ (j : Fin d) (G : Finset (Fin n)),
        (∀ i : Fin n, Φ i j = if i ∈ G then 1 else 0) → 0 < G.card →
        let nj : ℝ := (G.card : ℝ)
        let covJ : ℝ := (∑ i ∈ G, if r i ≤ 0 then (1 : ℝ) else 0) / nj
        let bandJ : ℝ := ∑ i ∈ G, if |r i| ≤ ε then (1 : ℝ) else 0
        τ - lam j * θstar j / nj ≤ (∑ i ∈ G, if r i ≤ ε then (1 : ℝ) else 0) / nj ∧
        (∑ i ∈ G, if r i < -ε then (1 : ℝ) else 0) / nj ≤ τ - lam j * θstar j / nj ∧
        |covJ - τ| ≤ (bandJ + |lam j * θstar j|) / nj)) := by
  have ha_pos : ∀ θ0 i, 0 < mmWeights Φ y ε θ0 i := fun θ0 i =>
    div_pos (by norm_num) (lt_of_lt_of_le hε (le_max_right _ _))
  have hA_quad : ∀ (θ0 v : Fin d → ℝ),
      dotProduct v (mmSystemMatrix Φ y lam ε θ0 *ᵥ v) =
        (∑ i : Fin n, mmWeights Φ y ε θ0 i * ((Φ *ᵥ v) i) ^ 2) +
        ∑ j : Fin d, lam j * (v j) ^ 2 := by
    intro θ0 v
    unfold mmSystemMatrix
    rw [Matrix.add_mulVec, dotProduct_add]
    congr 1
    · rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
        Matrix.vecMul_transpose, ← Matrix.mulVec_mulVec]
      unfold dotProduct
      simp only [Matrix.mulVec_diagonal]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    · unfold dotProduct
      simp only [Matrix.mulVec_diagonal]
      refine Finset.sum_congr rfl fun j _ => ?_
      ring
  have hA_sym : ∀ θ0 : Fin d → ℝ, (mmSystemMatrix Φ y lam ε θ0).IsHermitian := by
    intro θ0
    rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
    unfold mmSystemMatrix
    rw [Matrix.transpose_add, Matrix.diagonal_transpose, Matrix.transpose_mul,
      Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.diagonal_transpose,
      Matrix.mul_assoc]
  have hPD : ∀ θ0 : Fin d → ℝ, (mmSystemMatrix Φ y lam ε θ0).PosDef := by
    intro θ0
    rw [Matrix.posDef_iff_dotProduct_mulVec]
    refine ⟨hA_sym θ0, fun v hv => ?_⟩
    rw [star_trivial, hA_quad]
    have h1 : 0 ≤ ∑ i : Fin n, mmWeights Φ y ε θ0 i * ((Φ *ᵥ v) i) ^ 2 :=
      Finset.sum_nonneg fun i _ => mul_nonneg (le_of_lt (ha_pos θ0 i)) (sq_nonneg _)
    have hex : ∃ j : Fin d, v j ≠ 0 := by
      by_contra hall; push Not at hall; exact hv (funext hall)
    rcases hex with ⟨j0, hj0⟩
    have h2 : 0 < ∑ j : Fin d, lam j * (v j) ^ 2 := by
      have hterm : 0 < lam j0 * (v j0) ^ 2 := mul_pos (hlam j0) (sq_pos_of_ne_zero hj0)
      exact lt_of_lt_of_le hterm
        (Finset.single_le_sum (fun j _ => mul_nonneg (le_of_lt (hlam j)) (sq_nonneg _))
          (Finset.mem_univ j0))
    linarith
  have hG_diff : ∀ (θ0 θ1 : Fin d → ℝ),
      mmSurrogate Φ y lam τ ε θ0 θ0 - mmSurrogate Φ y lam τ ε θ0 θ1 =
        (1 / 2 : ℝ) * dotProduct (θ0 - θ1) (mmSystemMatrix Φ y lam ε θ0 *ᵥ (θ0 - θ1)) +
        dotProduct (θ0 - θ1) (mmSystemMatrix Φ y lam ε θ0 *ᵥ θ1 - mmSystemRhs Φ y τ ε θ0) := by
    intro θ0 θ1
    -- Expand both sides directly in terms of `a_i`, `Φ *ᵥ θ0`, `Φ *ᵥ θ1`, `lam_j`
    have hlin : ∀ u : Fin d → ℝ,
        dotProduct u (mmSystemMatrix Φ y lam ε θ0 *ᵥ θ1 - mmSystemRhs Φ y τ ε θ0) =
          (∑ i : Fin n, mmWeights Φ y ε θ0 i * (Φ *ᵥ u) i * ((Φ *ᵥ θ1) i - y i)) -
          (∑ i : Fin n, (τ - 1 / 2) * (Φ *ᵥ u) i) +
          ∑ j : Fin d, lam j * u j * θ1 j := by
      intro u
      rw [dotProduct_sub]
      have hL : dotProduct u (mmSystemMatrix Φ y lam ε θ0 *ᵥ θ1) =
          (∑ i : Fin n, mmWeights Φ y ε θ0 i * (Φ *ᵥ u) i * (Φ *ᵥ θ1) i) +
          ∑ j : Fin d, lam j * u j * θ1 j := by
        unfold mmSystemMatrix
        rw [Matrix.add_mulVec, dotProduct_add]
        congr 1
        · rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
            Matrix.vecMul_transpose, ← Matrix.mulVec_mulVec]
          unfold dotProduct
          simp only [Matrix.mulVec_diagonal]
          refine Finset.sum_congr rfl fun i _ => ?_; ring
        · unfold dotProduct
          simp only [Matrix.mulVec_diagonal]
          refine Finset.sum_congr rfl fun j _ => ?_; ring
      have hR : dotProduct u (mmSystemRhs Φ y τ ε θ0) =
          (∑ i : Fin n, mmWeights Φ y ε θ0 i * (Φ *ᵥ u) i * y i) +
          ∑ i : Fin n, (τ - 1 / 2) * (Φ *ᵥ u) i := by
        unfold mmSystemRhs
        rw [Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
        unfold dotProduct
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_; ring
      rw [hL, hR]
      have hsub : (∑ i : Fin n, mmWeights Φ y ε θ0 i * (Φ *ᵥ u) i * (Φ *ᵥ θ1) i) -
          (∑ i : Fin n, mmWeights Φ y ε θ0 i * (Φ *ᵥ u) i * y i) =
          ∑ i : Fin n, mmWeights Φ y ε θ0 i * (Φ *ᵥ u) i * ((Φ *ᵥ θ1) i - y i) := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_; ring
      linarith
    rw [hA_quad, hlin]
    unfold mmSurrogate huberQuadMaj mmWeights
    have hmul_sub : ∀ i : Fin n, (Φ *ᵥ (θ0 - θ1)) i = (Φ *ᵥ θ0) i - (Φ *ᵥ θ1) i := by
      intro i; rw [Matrix.mulVec_sub]; rfl
    simp_rw [hmul_sub]
    have hsum1 :
        (∑ i : Fin n,
          ((1 / 2 : ℝ) * (huberAbs ε (y i - (Φ *ᵥ θ0) i) +
              ((y i - (Φ *ᵥ θ0) i) ^ 2 - (y i - (Φ *ᵥ θ0) i) ^ 2) /
                (2 * max |y i - (Φ *ᵥ θ0) i| ε)) +
            (τ - 1 / 2) * (y i - (Φ *ᵥ θ0) i))) -
        (∑ i : Fin n,
          ((1 / 2 : ℝ) * (huberAbs ε (y i - (Φ *ᵥ θ0) i) +
              ((y i - (Φ *ᵥ θ1) i) ^ 2 - (y i - (Φ *ᵥ θ0) i) ^ 2) /
                (2 * max |y i - (Φ *ᵥ θ0) i| ε)) +
            (τ - 1 / 2) * (y i - (Φ *ᵥ θ1) i))) =
        (1 / 2 : ℝ) * (∑ i : Fin n,
          ((1 / 2 : ℝ) / max |y i - (Φ *ᵥ θ0) i| ε) * ((Φ *ᵥ θ0) i - (Φ *ᵥ θ1) i) ^ 2) +
        (∑ i : Fin n,
          ((1 / 2 : ℝ) / max |y i - (Φ *ᵥ θ0) i| ε) *
            ((Φ *ᵥ θ0) i - (Φ *ᵥ θ1) i) * ((Φ *ᵥ θ1) i - y i)) -
        (∑ i : Fin n, (τ - 1 / 2) * ((Φ *ᵥ θ0) i - (Φ *ᵥ θ1) i)) := by
      rw [← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      have hm_ne : max |y i - (Φ *ᵥ θ0) i| ε ≠ 0 :=
        ne_of_gt (lt_of_lt_of_le hε (le_max_right _ _))
      field_simp [hm_ne]
      ring
    have hsum2 :
        (1 / 2 : ℝ) * (∑ j : Fin d, lam j * (θ0 j) ^ 2) -
        (1 / 2 : ℝ) * (∑ j : Fin d, lam j * (θ1 j) ^ 2) =
        (1 / 2 : ℝ) * (∑ j : Fin d, lam j * ((θ0 - θ1) j) ^ 2) +
        ∑ j : Fin d, lam j * (θ0 - θ1) j * θ1 j := by
      rw [← mul_sub, ← Finset.sum_sub_distrib, Finset.mul_sum, Finset.mul_sum,
        ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp only [Pi.sub_apply]
      ring
    linarith
  have hscalar := thm_f2_1_huber_abs_majorizer_and_pinball_envelope ε hε
  refine ⟨hPD, ?_, ?_, ?_⟩
  · intro θ0 θ1 hsol
    dsimp only
    have hquad_sym : dotProduct (θ0 - θ1) (mmSystemMatrix Φ y lam ε θ0 *ᵥ (θ0 - θ1)) =
        dotProduct (θ1 - θ0) (mmSystemMatrix Φ y lam ε θ0 *ᵥ (θ1 - θ0)) := by
      have hneg : θ0 - θ1 = -(θ1 - θ0) := by ext j; simp
      rw [hneg, Matrix.mulVec_neg, dotProduct_neg, neg_dotProduct, neg_neg]
    have hdrop : mmSurrogate Φ y lam τ ε θ0 θ0 - mmSurrogate Φ y lam τ ε θ0 θ1 =
        (1 / 2 : ℝ) * dotProduct (θ1 - θ0) (mmSystemMatrix Φ y lam ε θ0 *ᵥ (θ1 - θ0)) := by
      rw [hG_diff θ0 θ1, hsol, sub_self, dotProduct_zero, add_zero, hquad_sym]
    have htouch : mmSurrogate Φ y lam τ ε θ0 θ0 = smoothRegPinballObj Φ y lam τ ε θ0 := by
      unfold mmSurrogate smoothRegPinballObj smoothPinball
      congr 1
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [hscalar.2.2.1]
    have hmaj : smoothRegPinballObj Φ y lam τ ε θ1 ≤ mmSurrogate Φ y lam τ ε θ0 θ1 := by
      unfold smoothRegPinballObj mmSurrogate smoothPinball
      refine add_le_add (Finset.sum_le_sum fun i _ => ?_) (le_refl _)
      have := hscalar.2.2.2.1 (y i - (Φ *ᵥ θ0) i) (y i - (Φ *ᵥ θ1) i)
      linarith
    have hquad_ge : (1 / 2 : ℝ) * ∑ j : Fin d, lam j * ((θ1 - θ0) j) ^ 2 ≤
        (1 / 2 : ℝ) * dotProduct (θ1 - θ0) (mmSystemMatrix Φ y lam ε θ0 *ᵥ (θ1 - θ0)) := by
      rw [hA_quad]
      have h1 : 0 ≤ ∑ i : Fin n, mmWeights Φ y ε θ0 i * ((Φ *ᵥ (θ1 - θ0)) i) ^ 2 :=
        Finset.sum_nonneg fun i _ => mul_nonneg (le_of_lt (ha_pos θ0 i)) (sq_nonneg _)
      linarith
    refine ⟨hdrop, by linarith, hquad_ge, ?_⟩
    intro hne
    have hsub_ne : θ1 - θ0 ≠ 0 := sub_ne_zero.mpr hne
    have hpos : 0 < dotProduct (θ1 - θ0) (mmSystemMatrix Φ y lam ε θ0 *ᵥ (θ1 - θ0)) := by
      have := (Matrix.posDef_iff_dotProduct_mulVec.mp (hPD θ0)).2 hsub_ne
      simpa [star_trivial] using this
    linarith
  · intro θ
    unfold exactRegPinballObj smoothRegPinballObj
    have hsum_lo : ∑ i : Fin n, pinballLoss τ (y i - (Φ *ᵥ θ) i) ≤
        ∑ i : Fin n, smoothPinball τ ε (y i - (Φ *ᵥ θ) i) :=
      Finset.sum_le_sum fun i _ => (hscalar.2.1 τ (y i - (Φ *ᵥ θ) i)).1
    have hsum_hi : ∑ i : Fin n, smoothPinball τ ε (y i - (Φ *ᵥ θ) i) ≤
        (∑ i : Fin n, pinballLoss τ (y i - (Φ *ᵥ θ) i)) + (n : ℝ) * ε / 4 := by
      calc ∑ i : Fin n, smoothPinball τ ε (y i - (Φ *ᵥ θ) i)
          ≤ ∑ i : Fin n, (pinballLoss τ (y i - (Φ *ᵥ θ) i) + ε / 4) :=
            Finset.sum_le_sum fun i _ => (hscalar.2.1 τ (y i - (Φ *ᵥ θ) i)).2
        _ = (∑ i : Fin n, pinballLoss τ (y i - (Φ *ᵥ θ) i)) + (n : ℝ) * ε / 4 := by
            rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
              nsmul_eq_mul]
            ring
    constructor <;> linarith
  · intro θstar hfix
    dsimp only
    have hkkt : ∀ j : Fin d,
        (∑ i : Fin n, Φ i j * ((1 / 2 : ℝ) * huberAbsDeriv ε (y i - (Φ *ᵥ θstar) i) + (τ - 1 / 2))) =
          lam j * θstar j := by
      intro j
      have hj := congrFun hfix j
      unfold mmSystemMatrix mmSystemRhs mmWeights at hj
      unfold huberAbsDeriv
      rw [Matrix.add_mulVec, Pi.add_apply, Matrix.mul_assoc, ← Matrix.mulVec_mulVec,
        ← Matrix.mulVec_mulVec, Matrix.mulVec_diagonal] at hj
      have hdiag : (Matrix.diagonal fun i => (1 / 2 : ℝ) / max |y i - (Φ *ᵥ θstar) i| ε) *ᵥ
          (Φ *ᵥ θstar) = fun i => (1 / 2 : ℝ) / max |y i - (Φ *ᵥ θstar) i| ε * (Φ *ᵥ θstar) i := by
        ext i; exact Matrix.mulVec_diagonal _ _ i
      rw [hdiag] at hj
      simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply] at hj
      have hrearr :
          (∑ i : Fin n, Φ i j * ((1 / 2 : ℝ) / max |y i - (Φ *ᵥ θstar) i| ε * y i + (τ - 1 / 2))) -
          (∑ i : Fin n, Φ i j * ((1 / 2 : ℝ) / max |y i - (Φ *ᵥ θstar) i| ε * (Φ *ᵥ θstar) i)) =
          ∑ i : Fin n, Φ i j * ((1 / 2 : ℝ) * ((y i - (Φ *ᵥ θstar) i) /
            max |y i - (Φ *ᵥ θstar) i| ε) + (τ - 1 / 2)) := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_
        have hm_ne : max |y i - (Φ *ᵥ θstar) i| ε ≠ 0 :=
          ne_of_gt (lt_of_lt_of_le hε (le_max_right _ _))
        field_simp [hm_ne]
        ring
      have hmul_eq : (∑ x : Fin n, Φ x j * ((1 / 2 : ℝ) / max |y x - ∑ x_1, Φ x x_1 * θstar x_1| ε *
          ∑ x_1, Φ x x_1 * θstar x_1)) =
          ∑ i : Fin n, Φ i j * ((1 / 2 : ℝ) / max |y i - (Φ *ᵥ θstar) i| ε * (Φ *ᵥ θstar) i) := rfl
      have hrhs_eq : (∑ x : Fin n, Φ x j * ((1 / 2 : ℝ) / max |y x - ∑ x_1, Φ x x_1 * θstar x_1| ε * y x +
          (τ - 1 / 2))) =
          ∑ i : Fin n, Φ i j * ((1 / 2 : ℝ) / max |y i - (Φ *ᵥ θstar) i| ε * y i + (τ - 1 / 2)) := rfl
      linarith
    refine ⟨hkkt, ?_⟩
    intro j G hΦ hGpos
    have hnj_pos : (0 : ℝ) < (G.card : ℝ) := by exact_mod_cast hGpos
    let r : Fin n → ℝ := fun i => y i - (Φ *ᵥ θstar) i
    have hsumG : ∑ i ∈ G, ((1 / 2 : ℝ) * huberAbsDeriv ε (r i) + (τ - 1 / 2)) =
        lam j * θstar j := by
      have h0 := hkkt j
      have hfilter : ∑ i : Fin n, Φ i j * ((1 / 2 : ℝ) * huberAbsDeriv ε (r i) + (τ - 1 / 2)) =
          ∑ i ∈ G, ((1 / 2 : ℝ) * huberAbsDeriv ε (r i) + (τ - 1 / 2)) := by
        calc ∑ i : Fin n, Φ i j * ((1 / 2 : ℝ) * huberAbsDeriv ε (r i) + (τ - 1 / 2))
            = ∑ i : Fin n, (if i ∈ G then (1 : ℝ) else 0) *
                ((1 / 2 : ℝ) * huberAbsDeriv ε (r i) + (τ - 1 / 2)) := by
              refine Finset.sum_congr rfl fun i _ => ?_; rw [hΦ i]
          _ = ∑ i : Fin n, if i ∈ G then ((1 / 2 : ℝ) * huberAbsDeriv ε (r i) + (τ - 1 / 2)) else 0 := by
              refine Finset.sum_congr rfl fun i _ => ?_; split_ifs <;> ring
          _ = ∑ i ∈ G, ((1 / 2 : ℝ) * huberAbsDeriv ε (r i) + (τ - 1 / 2)) := by
              rw [← Finset.sum_filter, Finset.filter_mem_eq_inter, Finset.univ_inter]
      linarith
    have hrew : ∀ i : Fin n,
        (1 / 2 : ℝ) * huberAbsDeriv ε (r i) + (τ - 1 / 2) =
          (huberAbsDeriv ε (r i) + 1) / 2 - (1 - τ) := by intro i; ring
    have hsum_lo : ∑ i ∈ G, (if ε < r i then (1 : ℝ) else 0) ≤
        ∑ i ∈ G, (huberAbsDeriv ε (r i) + 1) / 2 :=
      Finset.sum_le_sum fun i _ => (hscalar.2.2.2.2 (r i)).1
    have hsum_hi : ∑ i ∈ G, (huberAbsDeriv ε (r i) + 1) / 2 ≤
        ∑ i ∈ G, (if -ε ≤ r i then (1 : ℝ) else 0) :=
      Finset.sum_le_sum fun i _ => (hscalar.2.2.2.2 (r i)).2
    have hsum_mid : ∑ i ∈ G, (huberAbsDeriv ε (r i) + 1) / 2 =
        (G.card : ℝ) * (1 - τ) + lam j * θstar j := by
      have : ∑ i ∈ G, ((huberAbsDeriv ε (r i) + 1) / 2 - (1 - τ)) = lam j * θstar j := by
        rw [← hsumG]
        exact Finset.sum_congr rfl fun i _ => (hrew i).symm
      rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul] at this
      linarith
    have hcomp_hi : (∑ i ∈ G, if r i ≤ ε then (1 : ℝ) else 0) +
        (∑ i ∈ G, if ε < r i then (1 : ℝ) else 0) = (G.card : ℝ) := by
      rw [← Finset.sum_add_distrib]
      have : ∀ i : Fin n, (if r i ≤ ε then (1 : ℝ) else 0) + (if ε < r i then (1 : ℝ) else 0) = 1 := by
        intro i; split_ifs <;> linarith
      simp [this]
    have hcomp_lo : (∑ i ∈ G, if r i < -ε then (1 : ℝ) else 0) +
        (∑ i ∈ G, if -ε ≤ r i then (1 : ℝ) else 0) = (G.card : ℝ) := by
      rw [← Finset.sum_add_distrib]
      have : ∀ i : Fin n, (if r i < -ε then (1 : ℝ) else 0) + (if -ε ≤ r i then (1 : ℝ) else 0) = 1 := by
        intro i; split_ifs <;> linarith
      simp [this]
    have hcov_hi : (G.card : ℝ) * τ - lam j * θstar j ≤ ∑ i ∈ G, if r i ≤ ε then (1 : ℝ) else 0 := by
      linarith
    have hcov_lo : (∑ i ∈ G, if r i < -ε then (1 : ℝ) else 0) ≤ (G.card : ℝ) * τ - lam j * θstar j := by
      linarith
    have hpt1 : ∀ i : Fin n,
        (if r i ≤ ε then (1 : ℝ) else 0) ≤
          (if r i ≤ 0 then (1 : ℝ) else 0) + (if |r i| ≤ ε then (1 : ℝ) else 0) := by
      intro i
      by_cases h1 : r i ≤ ε <;> by_cases h2 : r i ≤ 0 <;> by_cases h3 : |r i| ≤ ε <;>
        simp only [h1, h2, h3, ↓reduceIte] <;> norm_num
      push Not at h2 h3
      rw [abs_of_pos h2] at h3
      linarith
    have hpt2 : ∀ i : Fin n,
        (if r i ≤ 0 then (1 : ℝ) else 0) ≤
          (if r i < -ε then (1 : ℝ) else 0) + (if |r i| ≤ ε then (1 : ℝ) else 0) := by
      intro i
      by_cases h1 : r i ≤ 0 <;> by_cases h2 : r i < -ε <;> by_cases h3 : |r i| ≤ ε <;>
        simp only [h1, h2, h3, ↓reduceIte] <;> norm_num
      push Not at h2 h3
      rw [abs_of_nonpos h1] at h3
      linarith
    have hs1 : ∑ i ∈ G, (if r i ≤ ε then (1 : ℝ) else 0) ≤
        (∑ i ∈ G, if r i ≤ 0 then (1 : ℝ) else 0) + (∑ i ∈ G, if |r i| ≤ ε then (1 : ℝ) else 0) := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_le_sum fun i _ => hpt1 i
    have hs2 : ∑ i ∈ G, (if r i ≤ 0 then (1 : ℝ) else 0) ≤
        (∑ i ∈ G, if r i < -ε then (1 : ℝ) else 0) + (∑ i ∈ G, if |r i| ≤ ε then (1 : ℝ) else 0) := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_le_sum fun i _ => hpt2 i
    refine ⟨?_, ?_, ?_⟩
    · rw [sub_le_iff_le_add, ← add_div, le_div_iff₀ hnj_pos]
      nlinarith
    · rw [div_le_iff₀ hnj_pos]
      have heq : (τ - lam j * θstar j / (G.card : ℝ)) * (G.card : ℝ) =
          (G.card : ℝ) * τ - lam j * θstar j := by
        field_simp [ne_of_gt hnj_pos]
      linarith
    · rw [abs_le]
      have habs_lo : -|lam j * θstar j| ≤ lam j * θstar j := neg_abs_le _
      have habs_hi : lam j * θstar j ≤ |lam j * θstar j| := le_abs_self _
      have hsub : (∑ i ∈ G, if r i ≤ 0 then (1 : ℝ) else 0) / (G.card : ℝ) - τ =
          ((∑ i ∈ G, if r i ≤ 0 then (1 : ℝ) else 0) - (G.card : ℝ) * τ) / (G.card : ℝ) := by
        field_simp [ne_of_gt hnj_pos]
      constructor
      · dsimp only [r] at hsub hs1 hcov_hi
        rw [hsub, ← neg_div, div_le_div_iff_of_pos_right hnj_pos]
        linarith
      · dsimp only [r] at hsub hs2 hcov_lo
        rw [hsub, div_le_div_iff_of_pos_right hnj_pos]
        linarith

private lemma pinballLoss_convex (τ x y t : ℝ) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    pinballLoss τ ((1 - t) * x + t * y) ≤ (1 - t) * pinballLoss τ x + t * pinballLoss τ y := by
  rw [pinballLoss_eq_abs_form, pinballLoss_eq_abs_form, pinballLoss_eq_abs_form]
  have habs : |(1 - t) * x + t * y| ≤ (1 - t) * |x| + t * |y| := by
    calc |(1 - t) * x + t * y| ≤ |(1 - t) * x| + |t * y| := abs_add_le _ _
      _ = |1 - t| * |x| + |t| * |y| := by rw [abs_mul, abs_mul]
      _ = (1 - t) * |x| + t * |y| := by rw [abs_of_nonneg (by linarith), abs_of_nonneg ht0]
  linarith

theorem thm_f2_3_batch_mvp_pinball_descent_and_fixed_point {n : ℕ}
    (S : Finset (Fin n)) (r : Fin n → ℝ) (τ : ℝ) (hτ0 : 0 < τ) (hτ1 : τ < 1) :
    (∀ Δ₁ Δ₂ t : ℝ, 0 ≤ t → t ≤ 1 →
      subsetShiftPinball S r τ ((1 - t) * Δ₁ + t * Δ₂) ≤
        (1 - t) * subsetShiftPinball S r τ Δ₁ + t * subsetShiftPinball S r τ Δ₂) ∧
    (∀ Δstar : ℝ,
      (∑ i ∈ S, if r i < Δstar then (1 : ℝ) else 0) ≤ τ * (S.card : ℝ) →
      τ * (S.card : ℝ) ≤ (∑ i ∈ S, if r i ≤ Δstar then (1 : ℝ) else 0) →
      (∀ Δ : ℝ, subsetShiftPinball S r τ Δstar ≤ subsetShiftPinball S r τ Δ) ∧
      (∀ η : ℝ, 0 ≤ η → η ≤ 1 →
        subsetShiftPinball S r τ (η * Δstar) ≤ subsetShiftPinball S r τ 0)) ∧
    (0 < S.card → ∀ Δ δ : ℝ, 0 < Δ → 0 < δ →
      subsetCoverage S r Δ ≤ τ - δ →
      subsetShiftPinball S r τ 0 - subsetShiftPinball S r τ Δ ≥
        δ * (S.card : ℝ) * Δ) ∧
    (∀ lo hi y q : ℝ, lo ≤ y → y ≤ hi →
      pinballLoss τ (y - clampTo lo hi q) ≤ pinballLoss τ (y - q)) ∧
    (0 < S.card →
      ((∀ Δ : ℝ, subsetShiftPinball S r τ 0 ≤ subsetShiftPinball S r τ Δ) ↔
        ((∑ i ∈ S, if r i < 0 then (1 : ℝ) else 0) ≤ τ * (S.card : ℝ) ∧
          τ * (S.card : ℝ) ≤ (∑ i ∈ S, if r i ≤ 0 then (1 : ℝ) else 0))) ∧
      ((∀ Δ : ℝ, subsetShiftPinball S r τ 0 ≤ subsetShiftPinball S r τ Δ) →
        τ ≤ subsetCoverage S r 0) ∧
      ((∀ Δ : ℝ, subsetShiftPinball S r τ 0 ≤ subsetShiftPinball S r τ Δ) →
        (∀ i ∈ S, r i ≠ 0) → subsetCoverage S r 0 = τ)) := by
  have hconv : ∀ Δ₁ Δ₂ t : ℝ, 0 ≤ t → t ≤ 1 →
      subsetShiftPinball S r τ ((1 - t) * Δ₁ + t * Δ₂) ≤
        (1 - t) * subsetShiftPinball S r τ Δ₁ + t * subsetShiftPinball S r τ Δ₂ := by
    intro Δ₁ Δ₂ t ht0 ht1
    unfold subsetShiftPinball
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    have heq : r i - ((1 - t) * Δ₁ + t * Δ₂) = (1 - t) * (r i - Δ₁) + t * (r i - Δ₂) := by ring
    rw [heq]
    exact pinballLoss_convex τ (r i - Δ₁) (r i - Δ₂) t ht0 ht1
  refine ⟨hconv, ?_, ?_, ?_, ?_⟩
  · intro Δstar hqLo hqHi
    have hopt : ∀ Δ : ℝ, subsetShiftPinball S r τ Δstar ≤ subsetShiftPinball S r τ Δ := by
      intro Δ
      unfold subsetShiftPinball
      by_cases hge : Δstar ≤ Δ
      · -- `Δ ≥ Δstar`: for each `i`, `ρ_τ(r_i - Δ) - ρ_τ(r_i - Δstar) ≥ (1[r_i ≤ Δstar] - τ) * (Δ - Δstar)`
        have hpt : ∀ i : Fin n,
            ((if r i ≤ Δstar then (1 : ℝ) else 0) - τ) * (Δ - Δstar) ≤
              pinballLoss τ (r i - Δ) - pinballLoss τ (r i - Δstar) := by
          intro i
          unfold pinballLoss
          split_ifs <;> nlinarith
        have hsum := Finset.sum_le_sum fun i (_ : i ∈ S) => hpt i
        rw [Finset.sum_sub_distrib, ← Finset.sum_mul, Finset.sum_sub_distrib, Finset.sum_const,
          nsmul_eq_mul] at hsum
        have hnn : 0 ≤ ((∑ i ∈ S, if r i ≤ Δstar then (1 : ℝ) else 0) - (S.card : ℝ) * τ) *
            (Δ - Δstar) :=
          mul_nonneg (by linarith) (sub_nonneg.mpr hge)
        linarith
      · push Not at hge
        -- `Δ < Δstar`: for each `i`, `ρ_τ(r_i - Δ) - ρ_τ(r_i - Δstar) ≥ (τ - 1[r_i < Δstar]) * (Δstar - Δ)`
        have hpt : ∀ i : Fin n,
            (τ - (if r i < Δstar then (1 : ℝ) else 0)) * (Δstar - Δ) ≤
              pinballLoss τ (r i - Δ) - pinballLoss τ (r i - Δstar) := by
          intro i
          unfold pinballLoss
          split_ifs <;> nlinarith
        have hsum := Finset.sum_le_sum fun i (_ : i ∈ S) => hpt i
        rw [Finset.sum_sub_distrib, ← Finset.sum_mul, Finset.sum_sub_distrib, Finset.sum_const,
          nsmul_eq_mul] at hsum
        have hnn : 0 ≤ ((S.card : ℝ) * τ - ∑ i ∈ S, if r i < Δstar then (1 : ℝ) else 0) *
            (Δstar - Δ) :=
          mul_nonneg (by linarith) (sub_nonneg.mpr (le_of_lt hge))
        linarith
    refine ⟨hopt, ?_⟩
    intro η hη0 hη1
    have hcomb : η * Δstar = (1 - η) * 0 + η * Δstar := by ring
    rw [hcomb]
    have hc := hconv 0 Δstar η hη0 hη1
    have ho := hopt 0
    nlinarith
  · intro hS Δ δ hΔ hδ hcov
    have hSpos : (0 : ℝ) < (S.card : ℝ) := by exact_mod_cast hS
    unfold subsetShiftPinball
    have hpt : ∀ i : Fin n,
        (τ - (if r i ≤ Δ then (1 : ℝ) else 0)) * Δ ≤
          pinballLoss τ (r i - 0) - pinballLoss τ (r i - Δ) := by
      intro i
      unfold pinballLoss
      split_ifs <;> nlinarith
    have hsum := Finset.sum_le_sum fun i (_ : i ∈ S) => hpt i
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul, Finset.sum_sub_distrib, Finset.sum_const,
      nsmul_eq_mul] at hsum
    unfold subsetCoverage at hcov
    have hcov_mul : (∑ i ∈ S, if r i ≤ Δ then (1 : ℝ) else 0) ≤ (τ - δ) * (S.card : ℝ) :=
      (div_le_iff₀ hSpos).mp hcov
    nlinarith
  · intro lo hi y q hlo hhi
    unfold clampTo pinballLoss
    by_cases hq_lo : q < lo
    · have hc : min hi (max lo q) = lo := by
        rw [max_eq_left (le_of_lt hq_lo), min_eq_right (le_trans hlo hhi)]
      rw [hc]
      split_ifs <;> nlinarith
    · push Not at hq_lo
      by_cases hq_hi : hi < q
      · have hc : min hi (max lo q) = hi := by
          rw [max_eq_right hq_lo, min_eq_left (le_of_lt hq_hi)]
        rw [hc]
        split_ifs <;> nlinarith
      · push Not at hq_hi
        have hc : min hi (max lo q) = q := by
          rw [max_eq_right hq_lo, min_eq_right hq_hi]
        rw [hc]
  · intro hS
    have hSpos : (0 : ℝ) < (S.card : ℝ) := by exact_mod_cast hS
    have hiff : (∀ Δ : ℝ, subsetShiftPinball S r τ 0 ≤ subsetShiftPinball S r τ Δ) ↔
        ((∑ i ∈ S, if r i < 0 then (1 : ℝ) else 0) ≤ τ * (S.card : ℝ) ∧
          τ * (S.card : ℝ) ≤ (∑ i ∈ S, if r i ≤ 0 then (1 : ℝ) else 0)) := by
      constructor
      · intro hmin
        constructor
        · -- Show `#{i ∈ S : r i < 0} ≤ τ * |S|` using a small negative shift `-m`
          let N := S.filter (fun i => r i < 0)
          by_cases hN : N.Nonempty
          · let m : ℝ := N.inf' hN (fun i => -r i)
            have hm_pos : 0 < m := by
              rw [Finset.lt_inf'_iff]
              intro i hi
              simp only [N, Finset.mem_filter] at hi
              linarith
            have hle_m : subsetShiftPinball S r τ 0 ≤ subsetShiftPinball S r τ (-m) := hmin (-m)
            have hpt : ∀ i ∈ S,
                pinballLoss τ (r i - (-m)) - pinballLoss τ (r i - 0) =
                  m * (τ - (if r i < 0 then (1 : ℝ) else 0)) := by
              intro i hi
              unfold pinballLoss
              by_cases hlt : r i < 0
              · have hiN : i ∈ N := Finset.mem_filter.mpr ⟨hi, hlt⟩
                have hm_le : m ≤ -r i := Finset.inf'_le (fun j => -r j) hiN
                have h1 : ¬ (0 ≤ r i - (-m)) ∨ r i - (-m) = 0 := by
                  rcases lt_or_eq_of_le (show r i - (-m) ≤ 0 by linarith) with h | h
                  · exact Or.inl (not_le_of_gt h)
                  · exact Or.inr h
                rcases h1 with hneg | hzero
                · simp only [hlt, ↓reduceIte, hneg, sub_zero, not_le.mpr hlt]
                  ring
                · simp only [hlt, ↓reduceIte, hzero, le_refl, sub_zero, not_le.mpr hlt]
                  nlinarith
              · push Not at hlt
                have hpos : 0 ≤ r i - (-m) := by linarith
                simp only [not_lt.mpr hlt, ↓reduceIte, hpos, hlt, sub_zero]
                ring
            have hsum : subsetShiftPinball S r τ (-m) - subsetShiftPinball S r τ 0 =
                m * (τ * (S.card : ℝ) - ∑ i ∈ S, if r i < 0 then (1 : ℝ) else 0) := by
              unfold subsetShiftPinball
              rw [← Finset.sum_sub_distrib, Finset.sum_congr rfl hpt, ← Finset.mul_sum,
                Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
              ring
            nlinarith
          · have hzero : ∑ i ∈ S, (if r i < 0 then (1 : ℝ) else 0) = 0 := by
              refine Finset.sum_eq_zero fun i hi => ?_
              have hnot : ¬ (r i < 0) := fun hlt => hN ⟨i, Finset.mem_filter.mpr ⟨hi, hlt⟩⟩
              simp [hnot]
            rw [hzero]
            exact mul_nonneg (le_of_lt hτ0) (le_of_lt hSpos)
        · -- Show `τ * |S| ≤ #{i ∈ S : r i ≤ 0}` using a small positive shift `+m`
          let P := S.filter (fun i => 0 < r i)
          by_cases hP : P.Nonempty
          · let m : ℝ := P.inf' hP (fun i => r i)
            have hm_pos : 0 < m := by
              rw [Finset.lt_inf'_iff]
              intro i hi
              simp only [P, Finset.mem_filter] at hi
              exact hi.2
            have hle_m : subsetShiftPinball S r τ 0 ≤ subsetShiftPinball S r τ m := hmin m
            have hpt : ∀ i ∈ S,
                pinballLoss τ (r i - m) - pinballLoss τ (r i - 0) =
                  m * ((if r i ≤ 0 then (1 : ℝ) else 0) - τ) := by
              intro i hi
              unfold pinballLoss
              by_cases hle : r i ≤ 0
              · have hneg : ¬ (0 ≤ r i - m) := by linarith
                rcases lt_or_eq_of_le hle with hlt | hzero
                · simp only [hle, ↓reduceIte, hneg, sub_zero, not_le.mpr hlt]
                  ring
                · have hneg' : ¬ (0 ≤ -m) := by linarith
                  simp only [hzero, le_refl, ↓reduceIte, sub_zero, zero_sub, hneg']
                  ring
              · push Not at hle
                have hiP : i ∈ P := Finset.mem_filter.mpr ⟨hi, hle⟩
                have hm_le : m ≤ r i := Finset.inf'_le (fun j => r j) hiP
                have hpos1 : 0 ≤ r i - m := by linarith
                have hpos0 : 0 ≤ r i := le_of_lt hle
                simp only [not_le.mpr hle, ↓reduceIte, hpos1, hpos0, sub_zero]
                ring
            have hsum : subsetShiftPinball S r τ m - subsetShiftPinball S r τ 0 =
                m * ((∑ i ∈ S, if r i ≤ 0 then (1 : ℝ) else 0) - τ * (S.card : ℝ)) := by
              unfold subsetShiftPinball
              rw [← Finset.sum_sub_distrib, Finset.sum_congr rfl hpt, ← Finset.mul_sum,
                Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
              ring
            nlinarith
          · have hall : ∑ i ∈ S, (if r i ≤ 0 then (1 : ℝ) else 0) = (S.card : ℝ) := by
              have h1 : ∀ i ∈ S, (if r i ≤ 0 then (1 : ℝ) else 0) = 1 := by
                intro i hi
                have hle : r i ≤ 0 := by
                  by_contra hgt
                  push Not at hgt
                  exact hP ⟨i, Finset.mem_filter.mpr ⟨hi, hgt⟩⟩
                simp [hle]
              rw [Finset.sum_congr rfl h1, Finset.sum_const, nsmul_eq_mul, mul_one]
            rw [hall]
            nlinarith
      · rintro ⟨hqLo, hqHi⟩ Δ
        unfold subsetShiftPinball
        by_cases hge : (0 : ℝ) ≤ Δ
        · have hpt : ∀ i : Fin n,
              ((if r i ≤ 0 then (1 : ℝ) else 0) - τ) * Δ ≤
                pinballLoss τ (r i - Δ) - pinballLoss τ (r i - 0) := by
            intro i; unfold pinballLoss; split_ifs <;> nlinarith
          have hsum := Finset.sum_le_sum fun i (_ : i ∈ S) => hpt i
          rw [Finset.sum_sub_distrib, ← Finset.sum_mul, Finset.sum_sub_distrib, Finset.sum_const,
            nsmul_eq_mul] at hsum
          have hnn : 0 ≤ ((∑ i ∈ S, if r i ≤ 0 then (1 : ℝ) else 0) - (S.card : ℝ) * τ) * Δ :=
            mul_nonneg (by linarith) hge
          linarith
        · push Not at hge
          have hpt : ∀ i : Fin n,
              ((if r i < 0 then (1 : ℝ) else 0) - τ) * Δ ≤
                pinballLoss τ (r i - Δ) - pinballLoss τ (r i - 0) := by
            intro i; unfold pinballLoss; split_ifs <;> nlinarith
          have hsum := Finset.sum_le_sum fun i (_ : i ∈ S) => hpt i
          rw [Finset.sum_sub_distrib, ← Finset.sum_mul, Finset.sum_sub_distrib, Finset.sum_const,
            nsmul_eq_mul] at hsum
          have hnn : 0 ≤ ((∑ i ∈ S, if r i < 0 then (1 : ℝ) else 0) - (S.card : ℝ) * τ) * Δ :=
            mul_nonneg_of_nonpos_of_nonpos (by linarith) (le_of_lt hge)
          linarith
    refine ⟨hiff, ?_, ?_⟩
    · intro hmin
      have hhi := (hiff.mp hmin).2
      unfold subsetCoverage
      rw [le_div_iff₀ hSpos]
      simpa using hhi
    · intro hmin hne
      have ⟨hlo, hhi⟩ := hiff.mp hmin
      have heq_sum : (∑ i ∈ S, if r i < 0 then (1 : ℝ) else 0) =
          (∑ i ∈ S, if r i ≤ 0 then (1 : ℝ) else 0) := by
        refine Finset.sum_congr rfl fun i hi => ?_
        have hiff_lt : r i < 0 ↔ r i ≤ 0 :=
          ⟨le_of_lt, fun hle => lt_of_le_of_ne hle (hne i hi)⟩
        simp [hiff_lt]
      unfold subsetCoverage
      rw [div_eq_iff (ne_of_gt hSpos)]
      linarith

/-! ### Family 3 Proofs (`F3.1` – `F3.3`) -/

theorem thm_f3_1_p_perp_projector_and_ood_subspace_escape :
    (∀ {d k m : ℕ} (U : Matrix (Fin d) (Fin k) ℝ) (_hU : Uᵀ * U = 1)
        (ΔW : Matrix (Fin m) (Fin d) ℝ),
      (pPerp U)ᵀ = pPerp U ∧
      pPerp U * pPerp U = pPerp U ∧
      pPerp U * U = 0 ∧
      pPerp U * pPar U = 0 ∧
      (∀ x : Fin d → ℝ, vecNormSq x = vecNormSq (pPar U *ᵥ x) + vecNormSq (pPerp U *ᵥ x)) ∧
      (∀ c : Fin k → ℝ, (ΔW * pPerp U) *ᵥ (U *ᵥ c) = 0)) ∧
    (∀ {d k m : ℕ} (U : Matrix (Fin d) (Fin k) ℝ), Uᵀ * U = 1 →
        ∀ (x : Fin d → ℝ), x ≠ 0 → ∀ (M : ℝ), 0 ≤ M →
      let γ : ℝ := vecNorm (pPerp U *ᵥ x) / vecNorm x
      (∀ ΔW : Matrix (Fin m) (Fin d) ℝ, HasOpNormLe ΔW M →
        vecNorm ((ΔW * pPerp U) *ᵥ x) ≤ γ * M * vecNorm x) ∧
      (1 ≤ m → 0 < γ →
        ∃ ΔW : Matrix (Fin m) (Fin d) ℝ,
          HasOpNormLe ΔW M ∧
          (∃ v : Fin d → ℝ, vecNorm v = 1 ∧ vecNorm (ΔW *ᵥ v) = M) ∧
          (∀ c : Fin k → ℝ, (ΔW * pPerp U) *ᵥ (U *ᵥ c) = 0) ∧
          vecNorm ((ΔW * pPerp U) *ᵥ x) = γ * M * vecNorm x)) ∧
    (∀ M : ℝ, 0 ≤ M →
      ∃ (U : Matrix (Fin 2) (Fin 1) ℝ) (ΔW : Matrix (Fin 1) (Fin 2) ℝ)
        (xClean xOod : Fin 2 → ℝ),
        Uᵀ * U = 1 ∧ HasOpNormLe ΔW M ∧
        vecNorm xClean = 1 ∧ pPar U *ᵥ xClean = xClean ∧
        vecNorm xOod = 1 ∧ vecNorm (pPerp U *ᵥ xOod) = 1 ∧
        (ΔW * pPerp U) *ᵥ xClean = 0 ∧
        vecNorm ((ΔW * pPerp U) *ᵥ xOod) = M) := by
  have hproj : ∀ {d k : ℕ} (U : Matrix (Fin d) (Fin k) ℝ), Uᵀ * U = 1 →
      (pPerp U)ᵀ = pPerp U ∧ pPerp U * pPerp U = pPerp U ∧
      pPerp U * U = 0 ∧ pPerp U * pPar U = 0 := by
    intro d k U hU
    have h1 : (pPerp U)ᵀ = pPerp U := by
      unfold pPerp
      rw [Matrix.transpose_sub, Matrix.transpose_one, Matrix.transpose_mul,
        Matrix.transpose_transpose]
    have h3 : pPerp U * U = 0 := by
      unfold pPerp
      rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc, hU, Matrix.mul_one, sub_self]
    have h4 : pPerp U * pPar U = 0 := by
      unfold pPar
      rw [← Matrix.mul_assoc, h3, Matrix.zero_mul]
    have h2 : pPerp U * pPerp U = pPerp U := by
      calc pPerp U * pPerp U = pPerp U * (1 - pPar U) := rfl
        _ = pPerp U * 1 - pPerp U * pPar U := Matrix.mul_sub _ _ _
        _ = pPerp U := by rw [Matrix.mul_one, h4, sub_zero]
    exact ⟨h1, h2, h3, h4⟩
  refine ⟨?_, ?_, ?_⟩
  · intro d k m U hU ΔW
    have ⟨h1, h2, h3, h4⟩ := hproj U hU
    refine ⟨h1, h2, h3, h4, ?_, ?_⟩
    · intro x
      have hx_eq : x = pPar U *ᵥ x + pPerp U *ᵥ x := by
        rw [← Matrix.add_mulVec]
        have : pPar U + pPerp U = 1 := by unfold pPar pPerp; abel
        rw [this, Matrix.one_mulVec]
      have horth : dotProduct (pPar U *ᵥ x) (pPerp U *ᵥ x) = 0 := by
        have hPT : (pPar U)ᵀ = pPar U := by
          unfold pPar; rw [Matrix.transpose_mul, Matrix.transpose_transpose]
        have hzero : (pPar U)ᵀ * pPerp U = 0 := by
          rw [hPT]
          have : (pPerp U * pPar U)ᵀ = 0ᵀ := congrArg Matrix.transpose h4
          rw [Matrix.transpose_mul, h1, hPT, Matrix.transpose_zero] at this
          exact this
        rw [dotProduct_mulVec_left, Matrix.mulVec_mulVec, hzero, Matrix.zero_mulVec, dotProduct_zero]
      conv_lhs => rw [hx_eq]
      unfold vecNormSq
      rw [dotProduct_add, add_dotProduct, add_dotProduct, horth, dotProduct_comm (pPerp U *ᵥ x),
        horth]
      ring
    · intro c
      rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, h3, Matrix.mul_zero, Matrix.zero_mulVec]
  · intro d k m U hU x hx M hM
    dsimp only
    have hx_pos : 0 < vecNorm x := vecNorm_pos_of_ne_zero hx
    have hγ_mul : vecNorm (pPerp U *ᵥ x) / vecNorm x * M * vecNorm x =
        M * vecNorm (pPerp U *ᵥ x) := by
      field_simp [ne_of_gt hx_pos]
    constructor
    · intro ΔW hOp
      rw [hγ_mul, ← Matrix.mulVec_mulVec]
      exact hOp (pPerp U *ᵥ x)
    · intro hm hγ
      have hp_pos : 0 < vecNorm (pPerp U *ᵥ x) := by
        have := mul_pos hγ hx_pos
        rwa [div_mul_cancel₀ _ (ne_of_gt hx_pos)] at this
      let i0 : Fin m := ⟨0, hm⟩
      let u : Fin m → ℝ := fun i => if i = i0 then 1 else 0
      let vhat : Fin d → ℝ := (1 / vecNorm (pPerp U *ᵥ x)) • (pPerp U *ᵥ x)
      let ΔW : Matrix (Fin m) (Fin d) ℝ := M • Matrix.vecMulVec u vhat
      have hu_normSq : vecNormSq u = 1 := by
        unfold vecNormSq dotProduct u
        simp
      have hu_norm : vecNorm u = 1 := by unfold vecNorm; rw [hu_normSq, Real.sqrt_one]
      have hv_norm : vecNorm vhat = 1 := by
        dsimp only [vhat]
        rw [vecNorm_smul_nonneg (div_nonneg zero_le_one (le_of_lt hp_pos))]
        field_simp [ne_of_gt hp_pos]
      have hv_normSq : vecNormSq vhat = 1 := by
        rw [← vecNorm_sq, hv_norm]; norm_num
      have hΔW_apply : ∀ w : Fin d → ℝ, ΔW *ᵥ w = (M * dotProduct vhat w) • u := by
        intro w
        dsimp only [ΔW]
        rw [Matrix.smul_mulVec, vecMulVec_mulVec_eq, smul_smul]
      have hOp : HasOpNormLe ΔW M := by
        intro w
        rw [hΔW_apply, vecNorm_smul, hu_norm, mul_one, abs_mul, abs_of_nonneg hM]
        have hcs := abs_dotProduct_le_vecNorm_mul vhat w
        rw [hv_norm, one_mul] at hcs
        exact mul_le_mul_of_nonneg_left hcs hM
      refine ⟨ΔW, hOp, ⟨vhat, hv_norm, ?_⟩, ?_, ?_⟩
      · rw [hΔW_apply]
        have hdot : dotProduct vhat vhat = 1 := hv_normSq
        rw [hdot, mul_one, vecNorm_smul_nonneg hM, hu_norm, mul_one]
      · intro c
        have ⟨_, _, h3, _⟩ := hproj U hU
        rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, h3, Matrix.mul_zero, Matrix.zero_mulVec]
      · rw [hγ_mul, ← Matrix.mulVec_mulVec, hΔW_apply]
        have hdot : dotProduct vhat (pPerp U *ᵥ x) = vecNorm (pPerp U *ᵥ x) := by
          dsimp only [vhat]
          rw [smul_dotProduct, smul_eq_mul]
          have hsq : dotProduct (pPerp U *ᵥ x) (pPerp U *ᵥ x) = (vecNorm (pPerp U *ᵥ x)) ^ 2 :=
            (vecNorm_sq _).symm
          rw [hsq]
          field_simp [ne_of_gt hp_pos]
        rw [hdot, vecNorm_smul_nonneg (mul_nonneg hM (le_of_lt hp_pos)), hu_norm, mul_one]
  · intro M hM
    let U : Matrix (Fin 2) (Fin 1) ℝ := !![1; 0]
    let ΔW : Matrix (Fin 1) (Fin 2) ℝ := !![0, M]
    let xClean : Fin 2 → ℝ := ![1, 0]
    let xOod : Fin 2 → ℝ := ![0, 1]
    have hPperp_eq : pPerp U = !![(0 : ℝ), 0; 0, 1] := by
      ext i j; fin_cases i <;> fin_cases j <;>
        simp [pPerp, U, Matrix.vecHead, Function.swap]
    have hPpar_eq : pPar U = !![(1 : ℝ), 0; 0, 0] := by
      ext i j; fin_cases i <;> fin_cases j <;>
        simp [pPar, U, Matrix.vecHead, Function.swap]
    refine ⟨U, ΔW, xClean, xOod, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · ext i j; fin_cases i; fin_cases j
      simp [U, Matrix.mul_apply, Fin.sum_univ_two]
    · intro v
      have h1 : vecNorm (ΔW *ᵥ v) = M * |v 1| := by
        unfold vecNorm vecNormSq
        have hsq : (ΔW *ᵥ v) ⬝ᵥ (ΔW *ᵥ v) = (M * |v 1|) ^ 2 := by
          simp only [ΔW, Matrix.mulVec, dotProduct, Fin.sum_univ_two, Fin.sum_univ_one,
            Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one,
            zero_mul, zero_add]
          rw [mul_pow, sq_abs]; ring
        rw [hsq, Real.sqrt_sq (mul_nonneg hM (abs_nonneg _))]
      have h2 : |v 1| ≤ vecNorm v := by
        have hsq : |v 1| ^ 2 ≤ vecNormSq v := by
          rw [sq_abs]
          unfold vecNormSq dotProduct
          rw [Fin.sum_univ_two]
          nlinarith [sq_nonneg (v 0)]
        calc |v 1| = Real.sqrt (|v 1| ^ 2) := (Real.sqrt_sq (abs_nonneg _)).symm
          _ ≤ Real.sqrt (vecNormSq v) := Real.sqrt_le_sqrt hsq
      rw [h1]
      exact mul_le_mul_of_nonneg_left h2 hM
    · unfold vecNorm vecNormSq
      simp [xClean, dotProduct, Fin.sum_univ_two]
    · ext i; fin_cases i <;>
        rw [hPpar_eq] <;>
        simp [xClean, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
    · unfold vecNorm vecNormSq
      simp [xOod, dotProduct, Fin.sum_univ_two]
    · rw [hPperp_eq]
      unfold vecNorm vecNormSq
      simp [xOod, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
    · ext i; fin_cases i
      rw [hPperp_eq]
      simp [ΔW, xClean, Matrix.mulVec, dotProduct, Matrix.mul_apply, Fin.sum_univ_two]
    · rw [hPperp_eq]
      unfold vecNorm vecNormSq
      have hsq : ((ΔW * !![(0 : ℝ), 0; 0, 1]) *ᵥ xOod) ⬝ᵥ
          ((ΔW * !![(0 : ℝ), 0; 0, 1]) *ᵥ xOod) = M ^ 2 := by
        simp [ΔW, xOod, Matrix.mulVec, dotProduct, Matrix.mul_apply, Fin.sum_univ_two]
        ring
      rw [hsq, Real.sqrt_sq hM]

theorem thm_f3_2_rms_clamp_single_step_and_eps_production_bound {D : ℕ} (hD : 1 ≤ D)
    (η : ℝ) (hη : 0 < η) (h Δ : Fin D → ℝ) :
    (0 ≤ idealClampScale η h Δ ∧ idealClampScale η h Δ ≤ 1 ∧
      vecNorm (idealClampScale η h Δ • Δ) = min (vecNorm Δ) (η * vecNorm h) ∧
      vecNorm (idealClampScale η h Δ • Δ) ≤ η * vecNorm h ∧
      vecRms (idealClampScale η h Δ • Δ) ≤ η * vecRms h ∧
      (idealClampScale η h Δ • Δ = Δ ↔ vecNorm Δ ≤ η * vecNorm h)) ∧
    (∀ ε : ℝ, 0 < ε →
      0 < prodClampScale η ε h Δ ∧ prodClampScale η ε h Δ ≤ 1 ∧
      vecRms (prodClampScale η ε h Δ • Δ) ≤ η * vecRmsEps ε h ∧
      vecRms (prodClampScale η ε h Δ • Δ) ≤ η * vecRms h + η * Real.sqrt ε) := by
  have hDpos : (0 : ℝ) < (D : ℝ) := by exact_mod_cast hD
  have hsD : 0 < Real.sqrt (D : ℝ) := Real.sqrt_pos.mpr hDpos
  constructor
  · have hs_bounds : 0 ≤ idealClampScale η h Δ ∧ idealClampScale η h Δ ≤ 1 := by
      unfold idealClampScale
      split_ifs with hz
      · norm_num
      · have hΔ_pos : 0 < vecNorm Δ := lt_of_le_of_ne (vecNorm_nonneg Δ) (Ne.symm hz)
        exact ⟨le_min zero_le_one (div_nonneg (mul_nonneg (le_of_lt hη) (vecNorm_nonneg h))
          (le_of_lt hΔ_pos)), min_le_left _ _⟩
    have hnorm_eq : vecNorm (idealClampScale η h Δ • Δ) = min (vecNorm Δ) (η * vecNorm h) := by
      rw [vecNorm_smul_nonneg hs_bounds.1]
      unfold idealClampScale
      split_ifs with hz
      · rw [hz, mul_zero]
        exact (min_eq_left (mul_nonneg (le_of_lt hη) (vecNorm_nonneg h))).symm
      · have hΔ_pos : 0 < vecNorm Δ := lt_of_le_of_ne (vecNorm_nonneg Δ) (Ne.symm hz)
        rw [min_mul_of_nonneg _ _ (le_of_lt hΔ_pos), one_mul, div_mul_cancel₀ _ hz]
    have hnorm_le : vecNorm (idealClampScale η h Δ • Δ) ≤ η * vecNorm h := by
      rw [hnorm_eq]; exact min_le_right _ _
    have hrms_le : vecRms (idealClampScale η h Δ • Δ) ≤ η * vecRms h := by
      rw [vecRms_eq_vecNorm_div_sqrt hD, vecRms_eq_vecNorm_div_sqrt hD, ← mul_div_assoc]
      exact div_le_div_of_nonneg_right hnorm_le (le_of_lt hsD)
    have hpass : idealClampScale η h Δ • Δ = Δ ↔ vecNorm Δ ≤ η * vecNorm h := by
      constructor
      · intro hfix
        rw [← hfix, hnorm_eq]
        exact min_le_right _ _
      · intro hle
        unfold idealClampScale
        split_ifs with hz
        · simp
        · have hΔ_pos : 0 < vecNorm Δ := lt_of_le_of_ne (vecNorm_nonneg Δ) (Ne.symm hz)
          have h1 : 1 ≤ η * vecNorm h / vecNorm Δ := (one_le_div hΔ_pos).mpr hle
          rw [min_eq_left h1, one_smul]
    exact ⟨hs_bounds.1, hs_bounds.2, hnorm_eq, hnorm_le, hrms_le, hpass⟩
  · intro ε hε
    have hrh_pos : 0 < vecRmsEps ε h :=
      Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (div_nonneg (vecNormSq_nonneg h) (le_of_lt hDpos)) hε)
    have hrd_pos : 0 < vecRmsEps ε Δ :=
      Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (div_nonneg (vecNormSq_nonneg Δ) (le_of_lt hDpos)) hε)
    have hden_pos : 0 < vecRmsEps ε Δ + ε := by linarith
    have hs_pos : 0 < prodClampScale η ε h Δ :=
      lt_min zero_lt_one (div_pos (mul_pos hη hrh_pos) hden_pos)
    have hs_le1 : prodClampScale η ε h Δ ≤ 1 := min_le_left _ _
    have hrms_le_eps : vecRms Δ ≤ vecRmsEps ε Δ := by
      unfold vecRms vecRmsEps
      exact Real.sqrt_le_sqrt (by linarith)
    have hrms_scale : vecRms (prodClampScale η ε h Δ • Δ) =
        prodClampScale η ε h Δ * vecRms Δ := by
      rw [vecRms_eq_vecNorm_div_sqrt hD, vecRms_eq_vecNorm_div_sqrt hD,
        vecNorm_smul_nonneg (le_of_lt hs_pos), mul_div_assoc]
    have hbound1 : vecRms (prodClampScale η ε h Δ • Δ) ≤ η * vecRmsEps ε h := by
      rw [hrms_scale]
      have h1 : prodClampScale η ε h Δ ≤ η * vecRmsEps ε h / (vecRmsEps ε Δ + ε) :=
        min_le_right _ _
      have h2 : prodClampScale η ε h Δ * vecRms Δ ≤
          (η * vecRmsEps ε h / (vecRmsEps ε Δ + ε)) * vecRms Δ :=
        mul_le_mul_of_nonneg_right h1 (vecRms_nonneg Δ)
      have h3 : vecRms Δ / (vecRmsEps ε Δ + ε) ≤ 1 := by
        rw [div_le_one hden_pos]; linarith
      have h4 : (η * vecRmsEps ε h / (vecRmsEps ε Δ + ε)) * vecRms Δ =
          (η * vecRmsEps ε h) * (vecRms Δ / (vecRmsEps ε Δ + ε)) := by ring
      nlinarith [mul_pos hη hrh_pos]
    have hsqrt_sub : vecRmsEps ε h ≤ vecRms h + Real.sqrt ε := by
      unfold vecRmsEps vecRms
      have hnn1 : 0 ≤ vecNormSq h / (D : ℝ) := div_nonneg (vecNormSq_nonneg h) (le_of_lt hDpos)
      have hsq : vecNormSq h / (D : ℝ) + ε ≤ (Real.sqrt (vecNormSq h / (D : ℝ)) + Real.sqrt ε) ^ 2 := by
        have ha := Real.sq_sqrt hnn1
        have hb := Real.sq_sqrt (le_of_lt hε)
        have hc := mul_nonneg (Real.sqrt_nonneg (vecNormSq h / (D : ℝ))) (Real.sqrt_nonneg ε)
        nlinarith
      calc Real.sqrt (vecNormSq h / (D : ℝ) + ε)
          ≤ Real.sqrt ((Real.sqrt (vecNormSq h / (D : ℝ)) + Real.sqrt ε) ^ 2) :=
            Real.sqrt_le_sqrt hsq
        _ = Real.sqrt (vecNormSq h / (D : ℝ)) + Real.sqrt ε :=
            Real.sqrt_sq (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
    exact ⟨hs_pos, hs_le1, hbound1, by nlinarith⟩

theorem thm_f3_3_l_layer_rms_clamp_universal_envelope_and_contrast :
    (∀ {D : ℕ} (η : ℝ) (_hη : 0 ≤ η) (h Δh : ℕ → Fin D → ℝ),
      (∀ l, h (l + 1) = h l + Δh l) →
      (∀ l, vecNorm (Δh l) ≤ η * vecNorm (h l)) →
      ∀ L : ℕ,
        vecNorm (h L) ≤ (1 + η) ^ L * vecNorm (h 0) ∧
        (η ≤ 1 → (1 - η) ^ L * vecNorm (h 0) ≤ vecNorm (h L))) ∧
    (∀ {D : ℕ} (_hD : 1 ≤ D) (η ε : ℝ) (_hη : 0 ≤ η), 0 ≤ ε →
        ∀ (h Δh : ℕ → Fin D → ℝ),
      (∀ l, h (l + 1) = h l + Δh l) →
      (∀ l, vecRms (Δh l) ≤ η * vecRms (h l) + η * Real.sqrt ε) →
      ∀ L : ℕ,
        vecRms (h L) ≤ vecRmsEps ε (h L) ∧
        vecRms (h L) ≤ (1 + η) ^ L * vecRms (h 0) + ((1 + η) ^ L - 1) * Real.sqrt ε) ∧
    (∀ {D : ℕ} (dW : ℕ → Matrix (Fin D) (Fin D) ℝ) (M : ℕ → ℝ) (h0 : Fin D → ℝ),
      (∀ l, 0 ≤ M l) → (∀ l, HasOpNormLe (dW l) (M l)) →
      ∀ L : ℕ,
        vecNorm (linearResidualRollout dW h0 L) ≤
          (∏ l ∈ Finset.range L, (1 + M l)) * vecNorm h0) ∧
    (∀ {D : ℕ} (_hD : 1 ≤ D) (M : ℕ → ℝ) (c : ℝ),
      (∀ l, 0 ≤ M l) → 0 ≤ c →
      ∃ (dW : ℕ → Matrix (Fin D) (Fin D) ℝ) (h0 : Fin D → ℝ),
        (∀ l, HasOpNormLe (dW l) (M l)) ∧ vecNorm h0 = c ∧
        ∀ L : ℕ,
          vecNorm (linearResidualRollout dW h0 L) =
            (∏ l ∈ Finset.range L, (1 + M l)) * c) ∧
    ((1 + (3 / 20 : ℝ)) ^ 8 < (306 / 100 : ℝ) ∧
      ((1 + (2 : ℝ)) ^ 8 : ℝ) = 6561 ∧
      2140 * (1 + (3 / 20 : ℝ)) ^ 8 < (1 + (2 : ℝ)) ^ 8) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro D η hη h Δh hstep hclamp L
    induction L with
    | zero =>
        simp
    | succ l ih =>
        rw [hstep l]
        have hup : vecNorm (h l + Δh l) ≤ (1 + η) ^ (l + 1) * vecNorm (h 0) := by
          have ht := vecNorm_add_le (h l) (Δh l)
          have hc := hclamp l
          have h1 : vecNorm (h l + Δh l) ≤ (1 + η) * vecNorm (h l) := by linarith
          calc vecNorm (h l + Δh l) ≤ (1 + η) * vecNorm (h l) := h1
            _ ≤ (1 + η) * ((1 + η) ^ l * vecNorm (h 0)) :=
                mul_le_mul_of_nonneg_left ih.1 (by linarith)
            _ = (1 + η) ^ (l + 1) * vecNorm (h 0) := by rw [pow_succ']; ring
        refine ⟨hup, ?_⟩
        intro hη1
        have hrev := vecNorm_sub_le_add (h l) (Δh l)
        have hc := hclamp l
        have hlo1 : (1 - η) * vecNorm (h l) ≤ vecNorm (h l + Δh l) := by linarith
        calc (1 - η) ^ (l + 1) * vecNorm (h 0)
            = (1 - η) * ((1 - η) ^ l * vecNorm (h 0)) := by rw [pow_succ']; ring
          _ ≤ (1 - η) * vecNorm (h l) :=
              mul_le_mul_of_nonneg_left (ih.2 hη1) (by linarith)
          _ ≤ vecNorm (h l + Δh l) := hlo1
  · intro D hD η ε hη hε h Δh hstep hclamp L
    have hshift : ∀ l : ℕ,
        vecRms (h l) + Real.sqrt ε ≤ (1 + η) ^ l * (vecRms (h 0) + Real.sqrt ε) := by
      intro l
      induction l with
      | zero => simp
      | succ k ih =>
          rw [hstep k]
          have ht := vecRms_add_le hD (h k) (Δh k)
          have hc := hclamp k
          have h1 : vecRms (h k + Δh k) + Real.sqrt ε ≤
              (1 + η) * (vecRms (h k) + Real.sqrt ε) := by linarith
          calc vecRms (h k + Δh k) + Real.sqrt ε
              ≤ (1 + η) * (vecRms (h k) + Real.sqrt ε) := h1
            _ ≤ (1 + η) * ((1 + η) ^ k * (vecRms (h 0) + Real.sqrt ε)) :=
                mul_le_mul_of_nonneg_left ih (by linarith)
            _ = (1 + η) ^ (k + 1) * (vecRms (h 0) + Real.sqrt ε) := by rw [pow_succ']; ring
    refine ⟨?_, by linarith [hshift L]⟩
    unfold vecRms vecRmsEps
    exact Real.sqrt_le_sqrt (by linarith)
  · intro D dW M h0 hM hOp L
    induction L with
    | zero => simp [linearResidualRollout]
    | succ l ih =>
        rw [linearResidualRollout, Matrix.add_mulVec, Matrix.one_mulVec, Finset.prod_range_succ]
        have ht := vecNorm_add_le (linearResidualRollout dW h0 l)
          (dW l *ᵥ linearResidualRollout dW h0 l)
        have ho := hOp l (linearResidualRollout dW h0 l)
        have h1 : vecNorm (linearResidualRollout dW h0 l +
            dW l *ᵥ linearResidualRollout dW h0 l) ≤
            (1 + M l) * vecNorm (linearResidualRollout dW h0 l) := by linarith
        have hmul := mul_le_mul_of_nonneg_left ih (by linarith [hM l])
        linarith
  · intro D hD M c hM hc
    let i0 : Fin D := ⟨0, hD⟩
    let v : Fin D → ℝ := fun i => if i = i0 then 1 else 0
    have hv_normSq : vecNormSq v = 1 := by unfold vecNormSq dotProduct v; simp
    have hv_norm : vecNorm v = 1 := by unfold vecNorm; rw [hv_normSq, Real.sqrt_one]
    let dW : ℕ → Matrix (Fin D) (Fin D) ℝ := fun l => M l • Matrix.vecMulVec v v
    let h0 : Fin D → ℝ := c • v
    have hOp : ∀ l, HasOpNormLe (dW l) (M l) := by
      intro l w
      dsimp only [dW]
      rw [Matrix.smul_mulVec, vecMulVec_mulVec_eq, smul_smul, vecNorm_smul, hv_norm, mul_one,
        abs_mul, abs_of_nonneg (hM l)]
      have hcs := abs_dotProduct_le_vecNorm_mul v w
      rw [hv_norm, one_mul] at hcs
      exact mul_le_mul_of_nonneg_left hcs (hM l)
    have hh0_norm : vecNorm h0 = c := by
      dsimp only [h0]
      rw [vecNorm_smul_nonneg hc, hv_norm, mul_one]
    have hroll : ∀ L : ℕ,
        linearResidualRollout dW h0 L = ((∏ l ∈ Finset.range L, (1 + M l)) * c) • v := by
      intro L
      induction L with
      | zero => simp [linearResidualRollout, h0]
      | succ l ih =>
          rw [linearResidualRollout, ih, Matrix.add_mulVec, Matrix.one_mulVec,
            Finset.prod_range_succ]
          dsimp only [dW]
          rw [Matrix.smul_mulVec, Matrix.mulVec_smul, vecMulVec_mulVec_eq]
          have hdot : dotProduct v v = 1 := hv_normSq
          rw [hdot, one_smul, smul_smul, ← add_smul]
          congr 1
          ring
    refine ⟨dW, h0, hOp, hh0_norm, ?_⟩
    intro L
    rw [hroll L]
    have hprod_nn : 0 ≤ (∏ l ∈ Finset.range L, (1 + M l)) * c :=
      mul_nonneg (Finset.prod_nonneg fun l _ => by linarith [hM l]) hc
    rw [vecNorm_smul_nonneg hprod_nn, hv_norm, mul_one]
  · refine ⟨by norm_num, by norm_num, by norm_num⟩

/-! ### Family 4 Proofs (`F4.1` – `F4.4`) -/

private lemma upperTri_det_eq_prod_diag {n : ℕ} (R : Matrix (Fin n) (Fin n) ℝ)
    (hR : IsUpperTri R) : R.det = ∏ i : Fin n, R i i := by
  have hlt : Rᵀ.IsLowerTriangular := by
    intro i j hij
    rw [Matrix.transpose_apply]
    exact hR j i hij
  rw [← Matrix.det_transpose, Matrix.det_of_isLowerTriangular Rᵀ hlt]
  rfl

private lemma upperTri_pos_diag_isUnit {n : ℕ} (R : Matrix (Fin n) (Fin n) ℝ)
    (hR : IsUpperTri R) (hdiag : ∀ i : Fin n, 0 < R i i) : IsUnit R := by
  rw [Matrix.isUnit_iff_isUnit_det, upperTri_det_eq_prod_diag R hR]
  exact isUnit_iff_ne_zero.mpr (ne_of_gt (Finset.prod_pos fun i _ => hdiag i))

private lemma upperTri_cholesky_unique {n : ℕ} (R₁ R₂ : Matrix (Fin n) (Fin n) ℝ)
    (hU1 : IsUpperTri R₁) (hD1 : ∀ i : Fin n, 0 < R₁ i i)
    (hU2 : IsUpperTri R₂) (hD2 : ∀ i : Fin n, 0 < R₂ i i)
    (hGram : R₁ᵀ * R₁ = R₂ᵀ * R₂) : R₁ = R₂ := by
  -- Strong induction on row index `k < n`: prove row `k` of `R₁` equals row `k` of `R₂`
  have hrow : ∀ (k : ℕ) (hk : k < n), ∀ j : Fin n, R₁ ⟨k, hk⟩ j = R₂ ⟨k, hk⟩ j := by
    intro k
    induction k using Nat.strong_induction_on with
    | ind k ih =>
        intro hk
        let fk : Fin n := ⟨k, hk⟩
        have hdiag_eq : R₁ fk fk = R₂ fk fk := by
          have hkk := congrFun (congrFun hGram fk) fk
          simp only [Matrix.mul_apply, Matrix.transpose_apply] at hkk
          have hsplit : ∀ R : Matrix (Fin n) (Fin n) ℝ, IsUpperTri R →
              (∑ i : Fin n, R i fk * R i fk) =
                (∑ i ∈ Finset.univ.filter (fun i : Fin n => i < fk), R i fk * R i fk) +
                R fk fk * R fk fk := by
            intro R hU
            have hzero : ∀ i : Fin n, fk < i → R i fk * R i fk = 0 := by
              intro i hi; rw [hU i fk hi, zero_mul]
            rw [← Finset.sum_filter_add_sum_filter_not Finset.univ (fun i : Fin n => i < fk)]
            congr 1
            rw [Finset.sum_eq_single fk]
            · intro i hi hne
              simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_lt] at hi
              exact hzero i (lt_of_le_of_ne hi (Ne.symm hne))
            · intro hnot
              exfalso
              simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_lt] at hnot
              exact hnot (le_refl fk)
          rw [hsplit R₁ hU1, hsplit R₂ hU2] at hkk
          have hlt_eq :
              (∑ i ∈ Finset.univ.filter (fun i : Fin n => i < fk), R₁ i fk * R₁ i fk) =
              (∑ i ∈ Finset.univ.filter (fun i : Fin n => i < fk), R₂ i fk * R₂ i fk) := by
            refine Finset.sum_congr rfl fun i hi => ?_
            simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi
            have hik : i.val < k := hi
            have h1 := ih i.val hik i.isLt fk
            simp only [Fin.eta] at h1
            rw [h1]
          rw [hlt_eq] at hkk
          have hsq : R₁ fk fk * R₁ fk fk = R₂ fk fk * R₂ fk fk := by linarith
          nlinarith [hD1 fk, hD2 fk]
        intro j
        rcases lt_trichotomy j fk with hlt | rfl | hgt
        · rw [hU1 fk j hlt, hU2 fk j hlt]
        · exact hdiag_eq
        · have hkj := congrFun (congrFun hGram fk) j
          simp only [Matrix.mul_apply, Matrix.transpose_apply] at hkj
          have hsplit : ∀ R : Matrix (Fin n) (Fin n) ℝ, IsUpperTri R →
              (∑ i : Fin n, R i fk * R i j) =
                (∑ i ∈ Finset.univ.filter (fun i : Fin n => i < fk), R i fk * R i j) +
                R fk fk * R fk j := by
            intro R hU
            rw [← Finset.sum_filter_add_sum_filter_not Finset.univ (fun i : Fin n => i < fk)]
            congr 1
            rw [Finset.sum_eq_single fk]
            · intro i hi hne
              simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_lt] at hi
              rw [hU i fk (lt_of_le_of_ne hi (Ne.symm hne)), zero_mul]
            · intro hnot
              exfalso
              simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_lt] at hnot
              exact hnot (le_refl fk)
          rw [hsplit R₁ hU1, hsplit R₂ hU2] at hkj
          have hlt_eq :
              (∑ i ∈ Finset.univ.filter (fun i : Fin n => i < fk), R₁ i fk * R₁ i j) =
              (∑ i ∈ Finset.univ.filter (fun i : Fin n => i < fk), R₂ i fk * R₂ i j) := by
            refine Finset.sum_congr rfl fun i hi => ?_
            simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi
            have h1 := ih i.val hi i.isLt fk
            have h2 := ih i.val hi i.isLt j
            simp only [Fin.eta] at h1 h2
            rw [h1, h2]
          rw [hlt_eq, hdiag_eq] at hkj
          have hmul : R₂ fk fk * R₁ fk j = R₂ fk fk * R₂ fk j := by linarith
          exact mul_left_cancel₀ (ne_of_gt (hD2 fk)) hmul
  ext i j
  exact hrow i.val i.isLt j

theorem thm_f4_1_canonical_thin_qr_existence_and_uniqueness {m n : ℕ}
    (W : Matrix (Fin m) (Fin n) ℝ)
    (hFull : ∀ x : Fin n → ℝ, W *ᵥ x = 0 → x = 0) :
    (∃ (Q : Matrix (Fin m) (Fin n) ℝ) (R : Matrix (Fin n) (Fin n) ℝ),
      Qᵀ * Q = 1 ∧ IsUpperTri R ∧ (∀ i : Fin n, 0 < R i i) ∧ W = Q * R) ∧
    (∀ (Q₁ Q₂ : Matrix (Fin m) (Fin n) ℝ) (R₁ R₂ : Matrix (Fin n) (Fin n) ℝ),
      Q₁ᵀ * Q₁ = 1 → IsUpperTri R₁ → (∀ i : Fin n, 0 < R₁ i i) → W = Q₁ * R₁ →
      Q₂ᵀ * Q₂ = 1 → IsUpperTri R₂ → (∀ i : Fin n, 0 < R₂ i i) → W = Q₂ * R₂ →
      Q₁ = Q₂ ∧ R₁ = R₂) := by
  constructor
  · -- Existence via LDL Cholesky on `G = Wᵀ * W` (PosDef from full column rank)
    let G : Matrix (Fin n) (Fin n) ℝ := Wᵀ * W
    have hG_sym : G.IsHermitian := by
      rw [Matrix.IsHermitian, Matrix.conjTranspose_eq_transpose_of_trivial]
      simp [G, Matrix.transpose_mul]
    have hG_pd : G.PosDef := by
      rw [Matrix.posDef_iff_dotProduct_mulVec]
      refine ⟨hG_sym, fun x hx => ?_⟩
      rw [star_trivial]
      have hquad : dotProduct x (G *ᵥ x) = vecNormSq (W *ᵥ x) := by
        dsimp only [G]
        rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
        rfl
      rw [hquad]
      have hWx_ne : W *ᵥ x ≠ 0 := fun h0 => hx (hFull x h0)
      exact vecNormSq_pos_of_ne_zero hWx_ne
    let L0 : Matrix (Fin n) (Fin n) ℝ := LDL.lower hG_pd
    let d0 : Fin n → ℝ := LDL.diagEntries hG_pd
    have hL0_tri : L0.IsLowerTriangular := LDL.isLowerTriangular_lower hG_pd
    have hFac0 : L0 * Matrix.diagonal d0 * L0ᵀ = G := by
      have h := LDL.lower_conj_diag hG_pd
      simpa [L0, d0, LDL.diag, Matrix.conjTranspose_eq_transpose_of_trivial] using h
    have hd0_pos : ∀ i : Fin n, 0 < d0 i := by
      intro i
      have hdiag := LDL.diag_eq_lowerInv_conj hG_pd
      have hrow_ne : LDL.lowerInv hG_pd i ≠ 0 := by
        intro hzero
        let _inst : Invertible (LDL.lowerInv hG_pd) := LDL.invertibleLowerInv hG_pd
        have h1 : (LDL.lowerInv hG_pd * ⅟(LDL.lowerInv hG_pd)) i i = 1 := by
          rw [mul_invOf_self]; simp
        have h0 : (LDL.lowerInv hG_pd * ⅟(LDL.lowerInv hG_pd)) i i = 0 := by
          simp [Matrix.mul_apply, hzero]
        linarith
      have hpos := hG_pd.dotProduct_mulVec_pos hrow_ne
      have heq : d0 i = dotProduct (LDL.lowerInv hG_pd i) (G *ᵥ LDL.lowerInv hG_pd i) := by
        have hEntry := congrFun (congrFun hdiag i) i
        dsimp only [d0]
        simp only [LDL.diag, Matrix.diagonal_apply_eq, Matrix.conjTranspose_eq_transpose_of_trivial,
          Matrix.mul_apply, Matrix.transpose_apply, dotProduct, Matrix.mulVec] at hEntry ⊢
        rw [hEntry]
        simp only [Finset.sum_mul, Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => ?_
        ring
      rw [heq]; exact hpos
    let L1 : Matrix (Fin n) (Fin n) ℝ := L0 * Matrix.diagonal (fun i => Real.sqrt (d0 i))
    have hL1_fac : L1 * L1ᵀ = G := by
      dsimp only [L1]
      rw [Matrix.transpose_mul, Matrix.diagonal_transpose]
      calc L0 * Matrix.diagonal (fun i => Real.sqrt (d0 i)) *
            (Matrix.diagonal (fun i => Real.sqrt (d0 i)) * L0ᵀ)
          = L0 * (Matrix.diagonal (fun i => Real.sqrt (d0 i)) *
              Matrix.diagonal (fun i => Real.sqrt (d0 i))) * L0ᵀ := by simp only [Matrix.mul_assoc]
        _ = L0 * Matrix.diagonal d0 * L0ᵀ := by
              rw [Matrix.diagonal_mul_diagonal]
              have hd_eq : (fun i => Real.sqrt (d0 i) * Real.sqrt (d0 i)) = d0 := by
                funext i; exact Real.mul_self_sqrt (le_of_lt (hd0_pos i))
              rw [hd_eq]
        _ = G := hFac0
    have hL1_tri : L1.IsLowerTriangular := by
      intro i j hij
      dsimp only [L1]
      rw [Matrix.mul_diagonal, hL0_tri hij, zero_mul]
    have hL1_diag_ne : ∀ i : Fin n, L1 i i ≠ 0 := by
      have hdet_pos : 0 < G.det := hG_pd.det_pos
      have hdet_eq : G.det = (∏ i : Fin n, L1 i i) ^ 2 := by
        rw [← hL1_fac, Matrix.det_mul, Matrix.det_transpose,
          Matrix.det_of_isLowerTriangular L1 hL1_tri]
        ring
      intro i hzero
      have hprod0 : ∏ j : Fin n, L1 j j = 0 := Finset.prod_eq_zero (Finset.mem_univ i) hzero
      rw [hprod0] at hdet_eq
      linarith
    let s : Fin n → ℝ := fun i => if 0 < L1 i i then 1 else -1
    let Lpos : Matrix (Fin n) (Fin n) ℝ := L1 * Matrix.diagonal s
    have hLpos_diag : ∀ i : Fin n, 0 < Lpos i i := by
      intro i
      dsimp only [Lpos, s]
      rw [Matrix.mul_diagonal]
      split_ifs with hp
      · linarith
      · have hlt : L1 i i < 0 := lt_of_le_of_ne (le_of_not_gt hp) (hL1_diag_ne i)
        linarith
    have hLpos_tri : Lpos.IsLowerTriangular := by
      intro i j hij
      dsimp only [Lpos]
      rw [Matrix.mul_diagonal, hL1_tri hij, zero_mul]
    have hLpos_fac : Lpos * Lposᵀ = G := by
      dsimp only [Lpos]
      rw [Matrix.transpose_mul, Matrix.diagonal_transpose]
      calc L1 * Matrix.diagonal s * (Matrix.diagonal s * L1ᵀ)
          = L1 * (Matrix.diagonal s * Matrix.diagonal s) * L1ᵀ := by simp only [Matrix.mul_assoc]
        _ = L1 * 1 * L1ᵀ := by
              rw [Matrix.diagonal_mul_diagonal]
              have hs1 : (fun i => s i * s i) = fun _ => (1 : ℝ) := by
                funext i; dsimp only [s]; split_ifs <;> ring
              rw [hs1, Matrix.diagonal_one]
        _ = G := by rw [Matrix.mul_one]; exact hL1_fac
    -- Set `R := Lposᵀ` (upper triangular, positive diagonal) and `Q := W * R⁻¹`
    let R : Matrix (Fin n) (Fin n) ℝ := Lposᵀ
    have hR_tri : IsUpperTri R := fun i j hij => hLpos_tri hij
    have hR_diag : ∀ i : Fin n, 0 < R i i := fun i => hLpos_diag i
    have hR_gram : Rᵀ * R = Wᵀ * W := by
      dsimp only [R]; rw [Matrix.transpose_transpose]; exact hLpos_fac
    have hR_unit : IsUnit R := upperTri_pos_diag_isUnit R hR_tri hR_diag
    have hR_det : IsUnit R.det := (Matrix.isUnit_iff_isUnit_det R).mp hR_unit
    have hRT_det : IsUnit Rᵀ.det := by rw [Matrix.det_transpose]; exact hR_det
    have hR_inv_mul : R⁻¹ * R = 1 := Matrix.nonsing_inv_mul R hR_det
    have hR_mul_inv : R * R⁻¹ = 1 := Matrix.mul_nonsing_inv R hR_det
    have hRT_inv_mul : (Rᵀ)⁻¹ * Rᵀ = 1 := Matrix.nonsing_inv_mul Rᵀ hRT_det
    let Q : Matrix (Fin m) (Fin n) ℝ := W * R⁻¹
    refine ⟨Q, R, ?_, hR_tri, hR_diag, ?_⟩
    · dsimp only [Q]
      rw [Matrix.transpose_mul, Matrix.transpose_nonsing_inv]
      calc (Rᵀ)⁻¹ * Wᵀ * (W * R⁻¹)
          = (Rᵀ)⁻¹ * (Wᵀ * W) * R⁻¹ := by simp only [Matrix.mul_assoc]
        _ = (Rᵀ)⁻¹ * (Rᵀ * R) * R⁻¹ := by rw [← hR_gram]
        _ = ((Rᵀ)⁻¹ * Rᵀ) * (R * R⁻¹) := by simp only [Matrix.mul_assoc]
        _ = 1 := by rw [hRT_inv_mul, hR_mul_inv, Matrix.mul_one]
    · dsimp only [Q]
      rw [Matrix.mul_assoc, hR_inv_mul, Matrix.mul_one]
  · intro Q₁ Q₂ R₁ R₂ hQ₁ hU₁ hD₁ hW₁ hQ₂ hU₂ hD₂ hW₂
    have hGram : R₁ᵀ * R₁ = R₂ᵀ * R₂ := by
      calc R₁ᵀ * R₁ = R₁ᵀ * (Q₁ᵀ * Q₁) * R₁ := by rw [hQ₁, Matrix.mul_one]
        _ = (Q₁ * R₁)ᵀ * (Q₁ * R₁) := by rw [Matrix.transpose_mul]; simp only [Matrix.mul_assoc]
        _ = Wᵀ * W := by rw [← hW₁]
        _ = (Q₂ * R₂)ᵀ * (Q₂ * R₂) := by rw [hW₂]
        _ = R₂ᵀ * (Q₂ᵀ * Q₂) * R₂ := by rw [Matrix.transpose_mul]; simp only [Matrix.mul_assoc]
        _ = R₂ᵀ * R₂ := by rw [hQ₂, Matrix.mul_one]
    have hR_eq : R₁ = R₂ := upperTri_cholesky_unique R₁ R₂ hU₁ hD₁ hU₂ hD₂ hGram
    have hR₁_det : IsUnit R₁.det :=
      (Matrix.isUnit_iff_isUnit_det R₁).mp (upperTri_pos_diag_isUnit R₁ hU₁ hD₁)
    have hQ_eq : Q₁ = Q₂ := by
      have hQR : Q₁ * R₁ = Q₂ * R₁ := by rw [← hW₁, hW₂, hR_eq]
      calc Q₁ = Q₁ * (R₁ * R₁⁻¹) := by rw [Matrix.mul_nonsing_inv R₁ hR₁_det, Matrix.mul_one]
        _ = (Q₁ * R₁) * R₁⁻¹ := by rw [Matrix.mul_assoc]
        _ = (Q₂ * R₁) * R₁⁻¹ := by rw [hQR]
        _ = Q₂ * (R₁ * R₁⁻¹) := by rw [Matrix.mul_assoc]
        _ = Q₂ := by rw [Matrix.mul_nonsing_inv R₁ hR₁_det, Matrix.mul_one]
    exact ⟨hQ_eq, hR_eq⟩

theorem thm_f4_2_thin_qr_isometry_preproj_and_reconstruction {m n : ℕ}
    (W Q : Matrix (Fin m) (Fin n) ℝ) (R : Matrix (Fin n) (Fin n) ℝ)
    (hQ : Qᵀ * Q = 1) (hW : W = Q * R) :
    (∀ h : Fin n → ℝ, Qᵀ *ᵥ (W *ᵥ h) = R *ᵥ h) ∧
    (∀ h₁ h₂ : Fin n → ℝ,
      dotProduct (W *ᵥ h₁) (W *ᵥ h₂) = dotProduct (R *ᵥ h₁) (R *ᵥ h₂) ∧
      dotProduct (W *ᵥ h₁) (W *ᵥ h₂) = dotProduct (Qᵀ *ᵥ (W *ᵥ h₁)) (Qᵀ *ᵥ (W *ᵥ h₂))) ∧
    (∀ h : Fin n → ℝ, vecNorm (W *ᵥ h) = vecNorm (R *ᵥ h) ∧
      vecNorm (W *ᵥ h) = vecNorm (Qᵀ *ᵥ (W *ᵥ h))) ∧
    (∀ h : Fin n → ℝ, W *ᵥ h ≠ 0 →
      Qᵀ *ᵥ ((1 / vecNorm (W *ᵥ h)) • (W *ᵥ h)) = (1 / vecNorm (R *ᵥ h)) • (R *ᵥ h)) ∧
    (∀ h : Fin n → ℝ, Q *ᵥ (Qᵀ *ᵥ (W *ᵥ h)) = W *ᵥ h) ∧
    (∀ (p : ℕ) (hp : p ≤ m) (h : Fin n → ℝ),
      prefixSlice hp (Q *ᵥ (Qᵀ *ᵥ (W *ᵥ h))) = prefixSlice hp (W *ᵥ h)) := by
  have hpre : ∀ h : Fin n → ℝ, Qᵀ *ᵥ (W *ᵥ h) = R *ᵥ h := by
    intro h
    rw [hW, Matrix.mulVec_mulVec, ← Matrix.mul_assoc, hQ, Matrix.one_mul]
  have hdot : ∀ h₁ h₂ : Fin n → ℝ,
      dotProduct (W *ᵥ h₁) (W *ᵥ h₂) = dotProduct (R *ᵥ h₁) (R *ᵥ h₂) := by
    intro h₁ h₂
    rw [hW, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, dotProduct_mulVec_left,
      Matrix.mulVec_mulVec, hQ, Matrix.one_mulVec]
  have hnorm : ∀ h : Fin n → ℝ, vecNorm (W *ᵥ h) = vecNorm (R *ᵥ h) := by
    intro h
    unfold vecNorm vecNormSq
    rw [hdot h h]
  have hrec : ∀ h : Fin n → ℝ, Q *ᵥ (Qᵀ *ᵥ (W *ᵥ h)) = W *ᵥ h := by
    intro h
    rw [hpre h, hW, Matrix.mulVec_mulVec]
  refine ⟨hpre, fun h₁ h₂ => ⟨hdot h₁ h₂, by rw [hpre h₁, hpre h₂, hdot h₁ h₂]⟩,
    fun h => ⟨hnorm h, by rw [hpre h, hnorm h]⟩, ?_, hrec, ?_⟩
  · intro h _
    rw [Matrix.mulVec_smul, hpre h, hnorm h]
  · intro p hp h
    rw [hrec h]

private lemma dotProduct_prefixSlice_eq_proj {m p : ℕ} (hp : p ≤ m) (u v : Fin m → ℝ) :
    dotProduct (prefixSlice hp u) (prefixSlice hp v) = dotProduct u (prefixProjMat p *ᵥ v) := by
  unfold dotProduct prefixSlice prefixProjMat
  simp only [Matrix.mulVec_diagonal]
  have hsum : (∑ i : Fin m, u i * ((if i.val < p then (1 : ℝ) else 0) * v i)) =
      ∑ i ∈ Finset.univ.filter (fun i : Fin m => i.val < p), u i * v i := by
    rw [Finset.sum_filter]
    refine Finset.sum_congr rfl fun i _ => ?_
    split_ifs <;> ring
  rw [hsum]
  refine Finset.sum_bij (fun (i : Fin p) _ => ⟨i.val, Nat.lt_of_lt_of_le i.isLt hp⟩) ?_ ?_ ?_ ?_
  · intro i _
    simp [i.isLt]
  · intro i₁ _ i₂ _ h
    ext
    exact congrArg (fun x : Fin m => x.val) h
  · intro j hj
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj
    exact ⟨⟨j.val, hj⟩, Finset.mem_univ _, by ext; rfl⟩
  · intro i _; rfl

theorem thm_f4_3_mrl_non_commutativity_iff_and_counterexample :
    (∀ {m n p : ℕ} (hpn : p ≤ n) (hnm : n ≤ m) (Q : Matrix (Fin m) (Fin n) ℝ),
      Qᵀ * Q = 1 →
      ((∀ a b : Fin n → ℝ,
          dotProduct (prefixSlice hpn (Qᵀ *ᵥ (Q *ᵥ a))) (prefixSlice hpn (Qᵀ *ᵥ (Q *ᵥ b))) =
          dotProduct (prefixSlice (le_trans hpn hnm) (Q *ᵥ a))
                     (prefixSlice (le_trans hpn hnm) (Q *ᵥ b))) ↔
        Qᵀ * prefixProjMat p * Q = prefixProjMat p)) ∧
    (∃ (W Q : Matrix (Fin 3) (Fin 2) ℝ) (R : Matrix (Fin 2) (Fin 2) ℝ)
       (h₁ h₂ : Fin 2 → ℝ),
      Qᵀ * Q = 1 ∧ IsUpperTri R ∧ (∀ i : Fin 2, 0 < R i i) ∧ W = Q * R ∧
      let x₁ := W *ᵥ h₁
      let x₂ := W *ᵥ h₂
      vecNorm x₁ = 1 ∧ vecNorm x₂ = 1 ∧
      dotProduct x₁ x₂ = -(3 / 5 : ℝ) ∧
      dotProduct (Qᵀ *ᵥ x₁) (Qᵀ *ᵥ x₂) = -(3 / 5 : ℝ) ∧
      dotProduct (prefixSlice (by decide : 1 ≤ 3) x₁)
                 (prefixSlice (by decide : 1 ≤ 3) x₂) = -(3 / 5 : ℝ) ∧
      dotProduct (prefixSlice (by decide : 1 ≤ 2) (Qᵀ *ᵥ x₁))
                 (prefixSlice (by decide : 1 ≤ 2) (Qᵀ *ᵥ x₂)) = (21 / 125 : ℝ) ∧
      dotProduct (prefixSlice (by decide : 1 ≤ 3) (Q *ᵥ (Qᵀ *ᵥ x₁)))
                 (prefixSlice (by decide : 1 ≤ 3) (Q *ᵥ (Qᵀ *ᵥ x₂))) = -(3 / 5 : ℝ)) := by
  constructor
  · intro m n p hpn hnm Q hQ
    have hsimp : ∀ a b : Fin n → ℝ,
        dotProduct (prefixSlice hpn (Qᵀ *ᵥ (Q *ᵥ a))) (prefixSlice hpn (Qᵀ *ᵥ (Q *ᵥ b))) =
          dotProduct a (prefixProjMat p *ᵥ b) ∧
        dotProduct (prefixSlice (le_trans hpn hnm) (Q *ᵥ a))
                   (prefixSlice (le_trans hpn hnm) (Q *ᵥ b)) =
          dotProduct a ((Qᵀ * prefixProjMat p * Q) *ᵥ b) := by
      intro a b
      constructor
      · rw [Matrix.mulVec_mulVec, hQ, Matrix.one_mulVec, Matrix.mulVec_mulVec, hQ,
          Matrix.one_mulVec, dotProduct_prefixSlice_eq_proj]
      · rw [dotProduct_prefixSlice_eq_proj, dotProduct_mulVec_left, Matrix.mulVec_mulVec,
          Matrix.mulVec_mulVec, Matrix.mul_assoc]
    constructor
    · intro hall
      ext i j
      let ei : Fin n → ℝ := fun t => if t = i then 1 else 0
      let ej : Fin n → ℝ := fun t => if t = j then 1 else 0
      have h := hall ei ej
      rw [(hsimp ei ej).1, (hsimp ei ej).2] at h
      have hL : dotProduct ei ((prefixProjMat p : Matrix (Fin n) (Fin n) ℝ) *ᵥ ej) =
          (prefixProjMat p : Matrix (Fin n) (Fin n) ℝ) i j := by
        simp [ei, ej, dotProduct, Matrix.mulVec]
      have hR : dotProduct ei ((Qᵀ * (prefixProjMat p : Matrix (Fin m) (Fin m) ℝ) * Q) *ᵥ ej) =
          (Qᵀ * (prefixProjMat p : Matrix (Fin m) (Fin m) ℝ) * Q) i j := by
        simp [ei, ej, dotProduct, Matrix.mulVec]
      linarith
    · intro hmat a b
      rw [(hsimp a b).1, (hsimp a b).2, hmat]
  · let Q : Matrix (Fin 3) (Fin 2) ℝ := !![3 / 5, -(4 / 5); 4 / 5, 3 / 5; 0, 0]
    let R : Matrix (Fin 2) (Fin 2) ℝ := 1
    let W : Matrix (Fin 3) (Fin 2) ℝ := Q
    let h₁ : Fin 2 → ℝ := ![3 / 5, -(4 / 5)]
    let h₂ : Fin 2 → ℝ := ![7 / 25, 24 / 25]
    have hQTQ : Qᵀ * Q = 1 := by
      ext i j; fin_cases i <;> fin_cases j <;>
        simp [Q, Matrix.mul_apply, Fin.sum_univ_three] <;> norm_num
    have hx₁ : W *ᵥ h₁ = ![1, 0, 0] := by
      ext i; fin_cases i <;>
        simp [W, Q, h₁, Matrix.mulVec, dotProduct, Fin.sum_univ_two] <;> norm_num
    have hx₂ : W *ᵥ h₂ = ![-(3 / 5), 4 / 5, 0] := by
      ext i; fin_cases i <;>
        simp [W, Q, h₂, Matrix.mulVec, dotProduct, Fin.sum_univ_two] <;> norm_num
    have hQTx₁ : Qᵀ *ᵥ (W *ᵥ h₁) = h₁ := by
      rw [show W = Q * R by simp [W, R], Matrix.mulVec_mulVec, ← Matrix.mul_assoc, hQTQ,
        Matrix.one_mul, Matrix.one_mulVec]
    have hQTx₂ : Qᵀ *ᵥ (W *ᵥ h₂) = h₂ := by
      rw [show W = Q * R by simp [W, R], Matrix.mulVec_mulVec, ← Matrix.mul_assoc, hQTQ,
        Matrix.one_mul, Matrix.one_mulVec]
    have hRec₁ : Q *ᵥ (Qᵀ *ᵥ (W *ᵥ h₁)) = W *ᵥ h₁ := by rw [hQTx₁]
    have hRec₂ : Q *ᵥ (Qᵀ *ᵥ (W *ᵥ h₂)) = W *ᵥ h₂ := by rw [hQTx₂]
    refine ⟨W, Q, R, h₁, h₂, hQTQ, ?_, ?_, by simp [W, R], ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro i j hij; fin_cases i <;> fin_cases j <;> simp_all [R]
    · intro i; fin_cases i <;> simp [R]
    · rw [hx₁]; unfold vecNorm vecNormSq
      simp [dotProduct, Fin.sum_univ_three]
    · rw [hx₂]; unfold vecNorm vecNormSq
      simp [dotProduct, Fin.sum_univ_three]; norm_num
    · rw [hx₁, hx₂]; simp [dotProduct, Fin.sum_univ_three]
    · rw [hQTx₁, hQTx₂]; simp [h₁, h₂, dotProduct, Fin.sum_univ_two]; norm_num
    · rw [hx₁, hx₂]; simp [prefixSlice, dotProduct]
    · rw [hQTx₁, hQTx₂]; simp [prefixSlice, h₁, h₂, dotProduct]; norm_num
    · rw [hRec₁, hRec₂, hx₁, hx₂]; simp [prefixSlice, dotProduct]

private lemma vecMulVec_trace_eq_vecNormSq {D : ℕ} (v : Fin D → ℝ) :
    (Matrix.vecMulVec v v).trace = vecNormSq v := by
  unfold Matrix.trace vecNormSq dotProduct
  simp [Matrix.diag_apply, Matrix.vecMulVec_apply]

theorem thm_f4_4_law_of_total_covariance_and_modality_split_defl240_iff :
    (∀ {ι : Type*} [DecidableEq ι] {D : ℕ} (S₁ S₂ : Finset ι), Disjoint S₁ S₂ →
        ∀ (w : ι → ℝ) (k : ι → Fin D → ℝ),
        0 < ∑ i ∈ S₁, w i → 0 < ∑ i ∈ S₂, w i →
      let W₁ := ∑ i ∈ S₁, w i
      let W₂ := ∑ i ∈ S₂, w i
      let W := W₁ + W₂
      let π₁ := W₁ / W
      let π₂ := W₂ / W
      let μ₁ := weightedMean S₁ w k
      let μ₂ := weightedMean S₂ w k
      let μAll := weightedMean (S₁ ∪ S₂) w k
      let cov₁ := weightedCov S₁ w k μ₁
      let cov₂ := weightedCov S₂ w k μ₂
      let covAll := weightedCov (S₁ ∪ S₂) w k μAll
      π₁ + π₂ = 1 ∧
      μAll = π₁ • μ₁ + π₂ • μ₂ ∧
      covAll = π₁ • cov₁ + π₂ • cov₂ + (π₁ * π₂) • Matrix.vecMulVec (μ₁ - μ₂) (μ₁ - μ₂) ∧
      covAll.trace = (π₁ • cov₁ + π₂ • cov₂).trace + π₁ * π₂ * vecNormSq (μ₁ - μ₂)) ∧
    (∀ (σQ2 εAx κ0 κ1 Ewithin ΔμSq π₁ π₂ lam0 lam2 : ℝ),
      0 < σQ2 → 0 ≤ εAx → εAx < κ1 → 0 < Ewithin →
      let Etot := Ewithin + π₁ * π₂ * ΔμSq
      (isoDeflMse σQ2 εAx κ1 Ewithin lam2 < isoBareMse σQ2 κ0 Ewithin ↔
        (κ1 - κ0) / (κ1 - εAx) < lam2 / Ewithin) ∧
      (isoDeflMse σQ2 εAx κ1 Ewithin lam2 < isoDeflMse σQ2 εAx κ1 Etot lam0 ↔
        (1 - εAx / κ1) * (lam0 - lam2) < π₁ * π₂ * ΔμSq)) ∧
    (∀ {D : ℕ} (covW : Matrix (Fin D) (Fin D) ℝ) (Δμ u₀ u₂ : Fin D → ℝ)
        (σQ2 εAx κ1 π₁ π₂ : ℝ),
      0 < σQ2 → 0 ≤ εAx → εAx < κ1 → 0 ≤ π₁ → 0 ≤ π₂ →
      vecNormSq u₀ = 1 →
      dotProduct u₀ (covW *ᵥ u₀) ≤ dotProduct u₂ (covW *ᵥ u₂) →
      let covAll := covW + (π₁ * π₂) • Matrix.vecMulVec Δμ Δμ
      let lam0 := dotProduct u₀ (covAll *ᵥ u₀)
      let lam2 := dotProduct u₂ (covW *ᵥ u₂)
      isoDeflMse σQ2 εAx κ1 covW.trace lam2 ≤ isoDeflMse σQ2 εAx κ1 covAll.trace lam0 ∧
      ((0 < π₁ * π₂ * (vecNormSq Δμ - (dotProduct u₀ Δμ) ^ 2) ∨
          (0 < εAx ∧ 0 < π₁ * π₂ * vecNormSq Δμ)) →
        isoDeflMse σQ2 εAx κ1 covW.trace lam2 < isoDeflMse σQ2 εAx κ1 covAll.trace lam0) ∧
      (π₁ * π₂ * vecNormSq Δμ = 0 →
        covAll = covW ∧
        isoDeflMse σQ2 εAx κ1 covW.trace (dotProduct u₀ (covW *ᵥ u₀)) =
          isoDeflMse σQ2 εAx κ1 covAll.trace lam0)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro ι _ D S₁ S₂ hdisj w k hW₁ hW₂
    dsimp only
    let W₁ := ∑ i ∈ S₁, w i
    let W₂ := ∑ i ∈ S₂, w i
    let W := W₁ + W₂
    have hWpos : 0 < W := add_pos hW₁ hW₂
    have hW_union : ∑ i ∈ S₁ ∪ S₂, w i = W := Finset.sum_union hdisj
    have hπsum : W₁ / W + W₂ / W = 1 := by
      rw [← add_div, div_self (ne_of_gt hWpos)]
    have hμ_eq : weightedMean (S₁ ∪ S₂) w k =
        (W₁ / W) • weightedMean S₁ w k + (W₂ / W) • weightedMean S₂ w k := by
      ext d
      simp only [weightedMean, Pi.add_apply, Pi.smul_apply, smul_eq_mul, hW_union,
        Finset.sum_union hdisj]
      dsimp only [W, W₁, W₂]
      field_simp [ne_of_gt hW₁, ne_of_gt hW₂, ne_of_gt hWpos]
    -- Helper: parallel-axis theorem on any subset `S`
    have hpar : ∀ (S : Finset ι) (hWS : 0 < ∑ i ∈ S, w i) (μAll : Fin D → ℝ),
        let μS := weightedMean S w k
        (∑ i ∈ S, w i • Matrix.vecMulVec (k i - μAll) (k i - μAll)) =
          (∑ i ∈ S, w i • Matrix.vecMulVec (k i - μS) (k i - μS)) +
          (∑ i ∈ S, w i) • Matrix.vecMulVec (μS - μAll) (μS - μAll) := by
      intro S hWS μAll
      dsimp only
      ext a b
      simp only [Matrix.add_apply, Matrix.sum_apply, Matrix.smul_apply, Matrix.vecMulVec_apply,
        Pi.sub_apply, smul_eq_mul]
      have hzero_a : ∑ i ∈ S, w i * (k i a - weightedMean S w k a) = 0 := by
        simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, weightedMean]
        rw [mul_div_cancel₀ _ (ne_of_gt hWS), sub_self]
      have hzero_b : ∑ i ∈ S, w i * (k i b - weightedMean S w k b) = 0 := by
        simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, weightedMean]
        rw [mul_div_cancel₀ _ (ne_of_gt hWS), sub_self]
      have hexp : ∀ i ∈ S,
          w i * ((k i a - μAll a) * (k i b - μAll b)) =
            w i * ((k i a - weightedMean S w k a) * (k i b - weightedMean S w k b)) +
            (w i * (k i a - weightedMean S w k a)) * (weightedMean S w k b - μAll b) +
            (weightedMean S w k a - μAll a) * (w i * (k i b - weightedMean S w k b)) +
            w i * ((weightedMean S w k a - μAll a) * (weightedMean S w k b - μAll b)) := by
        intro i _; ring
      rw [Finset.sum_congr rfl hexp, Finset.sum_add_distrib, Finset.sum_add_distrib,
        Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, ← Finset.sum_mul,
        hzero_a, hzero_b]
      ring
    have hcov_eq : weightedCov (S₁ ∪ S₂) w k (weightedMean (S₁ ∪ S₂) w k) =
        (W₁ / W) • weightedCov S₁ w k (weightedMean S₁ w k) +
        (W₂ / W) • weightedCov S₂ w k (weightedMean S₂ w k) +
        ((W₁ / W) * (W₂ / W)) •
          Matrix.vecMulVec (weightedMean S₁ w k - weightedMean S₂ w k)
                           (weightedMean S₁ w k - weightedMean S₂ w k) := by
      unfold weightedCov
      rw [hW_union, Finset.sum_union hdisj, hpar S₁ hW₁, hpar S₂ hW₂]
      have hd1 : weightedMean S₁ w k - weightedMean (S₁ ∪ S₂) w k =
          (W₂ / W) • (weightedMean S₁ w k - weightedMean S₂ w k) := by
        ext d
        rw [hμ_eq]
        simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
        have h1 : W₁ / W = 1 - W₂ / W := by linarith
        rw [h1]; ring
      have hd2 : weightedMean S₂ w k - weightedMean (S₁ ∪ S₂) w k =
          (-(W₁ / W)) • (weightedMean S₁ w k - weightedMean S₂ w k) := by
        ext d
        rw [hμ_eq]
        simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
        have h1 : W₂ / W = 1 - W₁ / W := by linarith
        rw [h1]; ring
      ext a b
      simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.vecMulVec_apply,
        smul_eq_mul, hd1, hd2, Pi.smul_apply]
      field_simp [ne_of_gt hW₁, ne_of_gt hW₂, ne_of_gt hWpos]
      ring
    have htr_eq : (weightedCov (S₁ ∪ S₂) w k (weightedMean (S₁ ∪ S₂) w k)).trace =
        ((W₁ / W) • weightedCov S₁ w k (weightedMean S₁ w k) +
          (W₂ / W) • weightedCov S₂ w k (weightedMean S₂ w k)).trace +
        (W₁ / W) * (W₂ / W) * vecNormSq (weightedMean S₁ w k - weightedMean S₂ w k) := by
      rw [hcov_eq, Matrix.trace_add, Matrix.trace_smul, smul_eq_mul, vecMulVec_trace_eq_vecNormSq]
    exact ⟨hπsum, hμ_eq, hcov_eq, htr_eq⟩
  · intro σQ2 εAx κ0 κ1 Ewithin ΔμSq π₁ π₂ lam0 lam2 hσ hε hεκ hEw
    dsimp only
    have hκ_pos : 0 < κ1 := lt_of_le_of_lt hε hεκ
    have hdiff_pos : 0 < κ1 - εAx := sub_pos.mpr hεκ
    constructor
    · unfold isoDeflMse isoBareMse
      rw [mul_lt_mul_iff_right₀ hσ, div_lt_div_iff₀ hdiff_pos hEw]
      constructor <;> intro h <;> nlinarith
    · unfold isoDeflMse
      rw [mul_lt_mul_iff_right₀ hσ]
      have hfactor : (1 - εAx / κ1) * (lam0 - lam2) = ((κ1 - εAx) * (lam0 - lam2)) / κ1 := by
        field_simp [ne_of_gt hκ_pos]
      rw [hfactor, div_lt_iff₀ hκ_pos]
      constructor <;> intro h <;> nlinarith
  · intro D covW Δμ u₀ u₂ σQ2 εAx κ1 π₁ π₂ hσ hε hεκ hπ₁ hπ₂ hu₀ hmax
    dsimp only
    have hκ_pos : 0 < κ1 := lt_of_le_of_lt hε hεκ
    have htr : (covW + (π₁ * π₂) • Matrix.vecMulVec Δμ Δμ).trace =
        covW.trace + π₁ * π₂ * vecNormSq Δμ := by
      rw [Matrix.trace_add, Matrix.trace_smul, smul_eq_mul, vecMulVec_trace_eq_vecNormSq]
    have hlam0 : dotProduct u₀ ((covW + (π₁ * π₂) • Matrix.vecMulVec Δμ Δμ) *ᵥ u₀) =
        dotProduct u₀ (covW *ᵥ u₀) + π₁ * π₂ * (dotProduct u₀ Δμ) ^ 2 := by
      rw [Matrix.add_mulVec, Matrix.smul_mulVec, vecMulVec_mulVec_eq, dotProduct_add,
        dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul, dotProduct_comm Δμ u₀]
      ring
    have hcs : (dotProduct u₀ Δμ) ^ 2 ≤ vecNormSq Δμ := by
      have h := dotProduct_cauchy_schwarz u₀ Δμ
      rw [hu₀, one_mul] at h
      exact h
    have hgap :
        isoDeflMse σQ2 εAx κ1 (covW + (π₁ * π₂) • Matrix.vecMulVec Δμ Δμ).trace
          (dotProduct u₀ ((covW + (π₁ * π₂) • Matrix.vecMulVec Δμ Δμ) *ᵥ u₀)) -
        isoDeflMse σQ2 εAx κ1 covW.trace (dotProduct u₂ (covW *ᵥ u₂)) =
        σQ2 * (εAx * (π₁ * π₂ * (dotProduct u₀ Δμ) ^ 2) +
          κ1 * (π₁ * π₂ * (vecNormSq Δμ - (dotProduct u₀ Δμ) ^ 2)) +
          (κ1 - εAx) * (dotProduct u₂ (covW *ᵥ u₂) - dotProduct u₀ (covW *ᵥ u₀))) := by
      unfold isoDeflMse
      rw [htr, hlam0]
      ring
    have hπ_nn : 0 ≤ π₁ * π₂ := mul_nonneg hπ₁ hπ₂
    refine ⟨?_, ?_, ?_⟩
    · have ht1 : 0 ≤ εAx * (π₁ * π₂ * (dotProduct u₀ Δμ) ^ 2) := by positivity
      have ht2 : 0 ≤ κ1 * (π₁ * π₂ * (vecNormSq Δμ - (dotProduct u₀ Δμ) ^ 2)) :=
        mul_nonneg (le_of_lt hκ_pos) (mul_nonneg hπ_nn (by linarith))
      have ht3 : 0 ≤ (κ1 - εAx) * (dotProduct u₂ (covW *ᵥ u₂) - dotProduct u₀ (covW *ᵥ u₀)) :=
        mul_nonneg (by linarith) (by linarith)
      nlinarith
    · intro hstrict
      have ht3 : 0 ≤ (κ1 - εAx) * (dotProduct u₂ (covW *ᵥ u₂) - dotProduct u₀ (covW *ᵥ u₀)) :=
        mul_nonneg (by linarith) (by linarith)
      rcases hstrict with hperp | ⟨hεpos, hpos⟩
      · have ht1 : 0 ≤ εAx * (π₁ * π₂ * (dotProduct u₀ Δμ) ^ 2) := by positivity
        have ht2 : 0 < κ1 * (π₁ * π₂ * (vecNormSq Δμ - (dotProduct u₀ Δμ) ^ 2)) :=
          mul_pos hκ_pos hperp
        nlinarith
      · have hdecomp : εAx * (π₁ * π₂ * (dotProduct u₀ Δμ) ^ 2) +
            κ1 * (π₁ * π₂ * (vecNormSq Δμ - (dotProduct u₀ Δμ) ^ 2)) =
            εAx * (π₁ * π₂ * vecNormSq Δμ) +
            (κ1 - εAx) * (π₁ * π₂ * (vecNormSq Δμ - (dotProduct u₀ Δμ) ^ 2)) := by ring
        have htA : 0 < εAx * (π₁ * π₂ * vecNormSq Δμ) := mul_pos hεpos hpos
        have htB : 0 ≤ (κ1 - εAx) * (π₁ * π₂ * (vecNormSq Δμ - (dotProduct u₀ Δμ) ^ 2)) :=
          mul_nonneg (by linarith) (mul_nonneg hπ_nn (by linarith))
        nlinarith
    · intro hzero
      have hterm0 : (π₁ * π₂) • Matrix.vecMulVec Δμ Δμ = 0 := by
        rcases mul_eq_zero.mp hzero with hπ0 | hΔ0
        · rw [hπ0, zero_smul]
        · have hΔz : Δμ = 0 := (vecNormSq_eq_zero_iff Δμ).mp hΔ0
          subst hΔz
          ext i j; simp
      have hcov0 : covW + (π₁ * π₂) • Matrix.vecMulVec Δμ Δμ = covW := by
        rw [hterm0, add_zero]
      exact ⟨hcov0, by rw [hcov0]⟩

/-! ### Family 5 Proofs (`F5.1` – `F5.4`) -/

theorem thm_f5_1_empirical_hessian_nullspace_dim_lower_bound {N K : ℕ} (hN : 1 ≤ N)
    (X : Matrix (Fin N) (Fin K) ℝ) :
    let Hhat := empiricalHessian X
    LinearMap.ker (Matrix.toLin' Hhat) = LinearMap.ker (Matrix.toLin' X) ∧
    Module.finrank ℝ (LinearMap.ker (Matrix.toLin' Hhat)) +
      Module.finrank ℝ (LinearMap.range (Matrix.toLin' X)) = K ∧
    Module.finrank ℝ (LinearMap.range (Matrix.toLin' X)) ≤ N ∧
    K - N ≤ Module.finrank ℝ (LinearMap.ker (Matrix.toLin' Hhat)) ∧
    (K : ℤ) - (N : ℤ) ≤ (Module.finrank ℝ (LinearMap.ker (Matrix.toLin' Hhat)) : ℤ) ∧
    (N < K → ∃ v : Fin K → ℝ, v ≠ 0 ∧ Hhat *ᵥ v = 0) := by
  dsimp only
  have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
  have hker : LinearMap.ker (Matrix.toLin' (empiricalHessian X)) =
      LinearMap.ker (Matrix.toLin' X) := by
    ext v
    simp only [LinearMap.mem_ker, Matrix.toLin'_apply]
    constructor
    · intro hHv
      have hquad : dotProduct v (empiricalHessian X *ᵥ v) = 0 := by
        rw [hHv, dotProduct_zero]
      unfold empiricalHessian at hquad
      rw [Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul, ← Matrix.mulVec_mulVec,
        Matrix.dotProduct_mulVec, Matrix.vecMul_transpose] at hquad
      have hns0 : vecNormSq (X *ᵥ v) = 0 := by
        rcases mul_eq_zero.mp hquad with hinv | hv0
        · exact absurd hinv (ne_of_gt (div_pos one_pos hNpos))
        · exact hv0
      exact (vecNormSq_eq_zero_iff (X *ᵥ v)).mp hns0
    · intro hXv
      unfold empiricalHessian
      rw [Matrix.smul_mulVec, ← Matrix.mulVec_mulVec, hXv, Matrix.mulVec_zero, smul_zero]
  have hrn : Module.finrank ℝ (LinearMap.range (Matrix.toLin' X)) +
      Module.finrank ℝ (LinearMap.ker (Matrix.toLin' X)) = K := by
    have h := LinearMap.finrank_range_add_finrank_ker (Matrix.toLin' X)
    simpa [Module.finrank_fin_fun] using h
  have hrn' : Module.finrank ℝ (LinearMap.ker (Matrix.toLin' (empiricalHessian X))) +
      Module.finrank ℝ (LinearMap.range (Matrix.toLin' X)) = K := by
    rw [hker, add_comm]; exact hrn
  have hrange_le : Module.finrank ℝ (LinearMap.range (Matrix.toLin' X)) ≤ N := by
    have h := Submodule.finrank_le (LinearMap.range (Matrix.toLin' X))
    simpa [Module.finrank_fin_fun] using h
  have hnat_lb : K - N ≤ Module.finrank ℝ (LinearMap.ker (Matrix.toLin' (empiricalHessian X))) := by
    omega
  have hint_lb : (K : ℤ) - (N : ℤ) ≤
      (Module.finrank ℝ (LinearMap.ker (Matrix.toLin' (empiricalHessian X))) : ℤ) := by
    omega
  refine ⟨hker, hrn', hrange_le, hnat_lb, hint_lb, ?_⟩
  intro hNK
  have hpos : 0 < Module.finrank ℝ (LinearMap.ker (Matrix.toLin' (empiricalHessian X))) := by
    omega
  have hne : LinearMap.ker (Matrix.toLin' (empiricalHessian X)) ≠ ⊥ := by
    intro hbot
    rw [hbot, finrank_bot] at hpos
    omega
  obtain ⟨v, hv_mem, hv_ne⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hne
  exact ⟨v, hv_ne, by simpa [LinearMap.mem_ker, Matrix.toLin'_apply] using hv_mem⟩

theorem thm_f5_2_nullspace_zero_insample_positive_oos_loss {N K m : ℕ}
    (hN : 1 ≤ N) (X : Matrix (Fin N) (Fin K) ℝ)
    (Htrue : Matrix (Fin K) (Fin K) ℝ) (lamMin : ℝ) (hlam : 0 < lamMin)
    (hTrue : LoewnerGeScalar Htrue lamMin) :
    let Hhat := empiricalHessian X
    (∀ ΔW : Matrix (Fin m) (Fin K) ℝ,
      (∀ r : Fin m, Hhat *ᵥ ΔW r = 0) →
      quadWeightLoss ΔW Hhat = 0 ∧
      lamMin * matFrobSq ΔW ≤ quadWeightLoss ΔW Htrue ∧
      (ΔW ≠ 0 → 0 < quadWeightLoss ΔW Htrue)) ∧
    (N < K → 1 ≤ m →
      ∃ ΔW : Matrix (Fin m) (Fin K) ℝ,
        matFrobSq ΔW = 1 ∧
        quadWeightLoss ΔW Hhat = 0 ∧
        lamMin ≤ quadWeightLoss ΔW Htrue) := by
  dsimp only
  have hpart1 : ∀ ΔW : Matrix (Fin m) (Fin K) ℝ,
      (∀ r : Fin m, empiricalHessian X *ᵥ ΔW r = 0) →
      quadWeightLoss ΔW (empiricalHessian X) = 0 ∧
      lamMin * matFrobSq ΔW ≤ quadWeightLoss ΔW Htrue ∧
      (ΔW ≠ 0 → 0 < quadWeightLoss ΔW Htrue) := by
    intro ΔW hnull
    have hin : quadWeightLoss ΔW (empiricalHessian X) = 0 := by
      rw [quadWeightLoss_eq_sum_quad]
      exact Finset.sum_eq_zero fun r _ => by rw [hnull r, dotProduct_zero]
    have hoos : lamMin * matFrobSq ΔW ≤ quadWeightLoss ΔW Htrue := by
      rw [matFrobSq_eq_sum_vecNormSq, Finset.mul_sum, quadWeightLoss_eq_sum_quad]
      exact Finset.sum_le_sum fun r _ => hTrue (ΔW r)
    refine ⟨hin, hoos, ?_⟩
    intro hne
    have hfrob_pos : 0 < matFrobSq ΔW := by
      rw [matFrobSq_eq_sum_vecNormSq]
      have hex : ∃ r : Fin m, ΔW r ≠ 0 := by
        by_contra hall; push Not at hall
        exact hne (by ext r c; exact congrFun (hall r) c)
      rcases hex with ⟨r0, hr0⟩
      exact lt_of_lt_of_le (vecNormSq_pos_of_ne_zero hr0)
        (Finset.single_le_sum (fun r _ => vecNormSq_nonneg (ΔW r)) (Finset.mem_univ r0))
    have hmul : 0 < lamMin * matFrobSq ΔW := mul_pos hlam hfrob_pos
    linarith
  refine ⟨hpart1, ?_⟩
  intro hNK hm
  obtain ⟨v, hv_ne, hv_null⟩ := (thm_f5_1_empirical_hessian_nullspace_dim_lower_bound hN X).2.2.2.2.2 hNK
  have hv_pos : 0 < vecNorm v := vecNorm_pos_of_ne_zero hv_ne
  let vhat : Fin K → ℝ := (1 / vecNorm v) • v
  have hvhat_ns : vecNormSq vhat = 1 := by
    dsimp only [vhat]
    rw [vecNormSq_smul, ← vecNorm_sq]
    field_simp [ne_of_gt hv_pos]
  have hvhat_null : empiricalHessian X *ᵥ vhat = 0 := by
    dsimp only [vhat]
    rw [Matrix.mulVec_smul, hv_null, smul_zero]
  let r0 : Fin m := ⟨0, hm⟩
  let ΔW : Matrix (Fin m) (Fin K) ℝ := Matrix.of fun r c => if r = r0 then vhat c else 0
  have hrow_eq : ∀ r : Fin m, ΔW r = if r = r0 then vhat else 0 := by
    intro r; ext c; dsimp only [ΔW]; simp only [Matrix.of_apply]; split_ifs <;> rfl
  have hfrob : matFrobSq ΔW = 1 := by
    rw [matFrobSq_eq_sum_vecNormSq]
    rw [Finset.sum_eq_single r0]
    · simp [hrow_eq r0, hvhat_ns]
    · intro r _ hne; simp [hrow_eq r, hne, vecNormSq]
    · intro hnot; exact absurd (Finset.mem_univ r0) hnot
  have hnull_rows : ∀ r : Fin m, empiricalHessian X *ᵥ ΔW r = 0 := by
    intro r
    rw [hrow_eq r]
    split_ifs
    · exact hvhat_null
    · exact Matrix.mulVec_zero _
  have ⟨hin, hoos, _⟩ := hpart1 ΔW hnull_rows
  rw [hfrob, mul_one] at hoos
  exact ⟨ΔW, hfrob, hin, hoos⟩

theorem thm_f5_3_isotropic_optimism_ratios_and_ridge_explosion :
    (∀ {K : ℕ} (N : ℕ) (PR : Matrix (Fin K) (Fin K) ℝ),
      1 ≤ N → N < K → IsOrthProj PR → PR.trace = (N : ℝ) →
      let Pperp : Matrix (Fin K) (Fin K) ℝ := 1 - PR
      let I_K : Matrix (Fin K) (Fin K) ℝ := 1
      IsOrthProj Pperp ∧
      Pperp.trace = ((K : ℝ) - (N : ℝ)) ∧
      I_K.trace / Pperp.trace = (K : ℝ) / ((K : ℝ) - (N : ℝ)) ∧
      (1 : ℝ) < I_K.trace / Pperp.trace ∧
      I_K.trace / PR.trace = (K : ℝ) / (N : ℝ) ∧
      Pperp.trace / PR.trace = ((K : ℝ) - (N : ℝ)) / (N : ℝ)) ∧
    (∀ {K : ℕ} (N : ℕ) (PR : Matrix (Fin K) (Fin K) ℝ) (μ d : ℝ),
      1 ≤ N → N < K → IsOrthProj PR → PR.trace = (N : ℝ) → 0 < μ → 0 < d →
      let Pperp : Matrix (Fin K) (Fin K) ℝ := 1 - PR
      let Hhat : Matrix (Fin K) (Fin K) ℝ := μ • PR
      let Hd : Matrix (Fin K) (Fin K) ℝ := μ • PR + d • (1 : Matrix (Fin K) (Fin K) ℝ)
      let HdInv : Matrix (Fin K) (Fin K) ℝ := (1 / (μ + d)) • PR + (1 / d) • Pperp
      Hd * HdInv = 1 ∧
      (HdInv * Hhat * HdInv).trace = (N : ℝ) * μ / (μ + d) ^ 2 ∧
      (HdInv * HdInv).trace = (N : ℝ) / (μ + d) ^ 2 + ((K : ℝ) - (N : ℝ)) / d ^ 2 ∧
      (HdInv * HdInv).trace / (HdInv * Hhat * HdInv).trace =
        (1 / μ) * (1 + (((K : ℝ) - (N : ℝ)) / (N : ℝ)) * (1 + μ / d) ^ 2)) ∧
    (∀ (N K₁ K₂ : ℕ) (μ d : ℝ),
      1 ≤ N → N < K₁ → K₁ < K₂ → 0 < μ → 0 < d →
      (1 / μ) * (1 + (((K₁ : ℝ) - (N : ℝ)) / (N : ℝ)) * (1 + μ / d) ^ 2) <
      (1 / μ) * (1 + (((K₂ : ℝ) - (N : ℝ)) / (N : ℝ)) * (1 + μ / d) ^ 2)) ∧
    (∀ N K : ℕ, 1 ≤ K → K < N →
      ((N : ℝ) / ((N : ℝ) - (K : ℝ)) ≤ 2 ↔ 2 * K ≤ N)) ∧
    ((((9216 : ℝ) - 2048) / 9216 = (7 / 9 : ℝ)) ∧
      (((2560 : ℝ) - 2048) / 2560 = (1 / 5 : ℝ)) ∧
      ((9216 : ℝ) / 2560 = (18 / 5 : ℝ)) ∧
      ((((9216 : ℝ) - 2048) / 2048) / (((2560 : ℝ) - 2048) / 2048) = (14 : ℝ))) := by
  have htr1 : ∀ (K : ℕ), (1 : Matrix (Fin K) (Fin K) ℝ).trace = (K : ℝ) := by
    intro K; simp [Matrix.trace]
  have hproj_comp : ∀ {K : ℕ} (PR : Matrix (Fin K) (Fin K) ℝ), IsOrthProj PR →
      IsOrthProj (1 - PR) ∧ PR * (1 - PR) = 0 ∧ (1 - PR) * PR = 0 := by
    intro K PR ⟨hsym, hidem⟩
    have h1 : (1 - PR)ᵀ = 1 - PR := by rw [Matrix.transpose_sub, Matrix.transpose_one, hsym]
    have h2 : PR * (1 - PR) = 0 := by rw [Matrix.mul_sub, Matrix.mul_one, hidem, sub_self]
    have h3 : (1 - PR) * PR = 0 := by rw [Matrix.sub_mul, Matrix.one_mul, hidem, sub_self]
    have h4 : (1 - PR) * (1 - PR) = 1 - PR := by
      rw [Matrix.mul_sub, Matrix.mul_one, h3, sub_zero]
    exact ⟨⟨h1, h4⟩, h2, h3⟩
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro K N PR hN hNK hPR htrPR
    dsimp only
    have ⟨hPp, _, _⟩ := hproj_comp PR hPR
    have htrPp : (1 - PR).trace = (K : ℝ) - (N : ℝ) := by
      rw [Matrix.trace_sub, htr1, htrPR]
    have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
    have hKNpos : (0 : ℝ) < (K : ℝ) - (N : ℝ) := by
      have : (N : ℝ) < (K : ℝ) := by exact_mod_cast hNK
      linarith
    refine ⟨hPp, htrPp, by rw [htr1, htrPp], ?_, by rw [htr1, htrPR], by rw [htrPp, htrPR]⟩
    rw [htr1, htrPp, one_lt_div hKNpos]
    linarith
  · intro K N PR μ d hN hNK hPR htrPR hμ hd
    dsimp only
    have ⟨⟨_, hPp_idem⟩, hPR_Pp, hPp_PR⟩ := hproj_comp PR hPR
    have htrPp : (1 - PR).trace = (K : ℝ) - (N : ℝ) := by
      rw [Matrix.trace_sub, htr1, htrPR]
    have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
    have hμd_pos : 0 < μ + d := add_pos hμ hd
    have hHd_eq : μ • PR + d • (1 : Matrix (Fin K) (Fin K) ℝ) =
        (μ + d) • PR + d • (1 - PR) := by
      rw [smul_sub, add_smul, add_assoc, add_sub_cancel]
    have hinv : (μ • PR + d • (1 : Matrix (Fin K) (Fin K) ℝ)) *
        ((1 / (μ + d)) • PR + (1 / d) • (1 - PR)) = 1 := by
      rw [hHd_eq, Matrix.add_mul, Matrix.mul_add, Matrix.mul_add]
      simp only [Matrix.smul_mul, Matrix.mul_smul, smul_smul, hPR.2, hPp_idem,
        hPR_Pp, hPp_PR, smul_zero, add_zero, zero_add]
      have h1 : 1 / (μ + d) * (μ + d) = 1 := one_div_mul_cancel (ne_of_gt hμd_pos)
      have h2 : 1 / d * d = 1 := one_div_mul_cancel (ne_of_gt hd)
      rw [h1, h2, one_smul, one_smul, add_sub_cancel]
    have hmid : (((1 / (μ + d)) • PR + (1 / d) • (1 - PR)) * (μ • PR) *
        ((1 / (μ + d)) • PR + (1 / d) • (1 - PR))) =
        (μ / (μ + d) ^ 2) • PR := by
      rw [Matrix.add_mul, Matrix.mul_add]
      simp only [Matrix.smul_mul, Matrix.mul_smul, smul_smul, hPR.2, hPp_PR, hPR_Pp,
        smul_zero, add_zero]
      congr 1
      field_simp [ne_of_gt hμd_pos]
    have hsq : (((1 / (μ + d)) • PR + (1 / d) • (1 - PR)) *
        ((1 / (μ + d)) • PR + (1 / d) • (1 - PR))) =
        (1 / (μ + d) ^ 2) • PR + (1 / d ^ 2) • (1 - PR) := by
      rw [Matrix.add_mul, Matrix.mul_add, Matrix.mul_add]
      simp only [Matrix.smul_mul, Matrix.mul_smul, smul_smul, hPR.2, hPp_idem,
        hPR_Pp, hPp_PR, smul_zero, add_zero, zero_add]
      congr 1 <;> congr 1 <;> field_simp [ne_of_gt hμd_pos, ne_of_gt hd]
    have htr_mid : ((((1 / (μ + d)) • PR + (1 / d) • (1 - PR)) * (μ • PR) *
        ((1 / (μ + d)) • PR + (1 / d) • (1 - PR)))).trace = (N : ℝ) * μ / (μ + d) ^ 2 := by
      rw [hmid, Matrix.trace_smul, smul_eq_mul, htrPR]; ring
    have htr_sq : ((((1 / (μ + d)) • PR + (1 / d) • (1 - PR)) *
        ((1 / (μ + d)) • PR + (1 / d) • (1 - PR)))).trace =
        (N : ℝ) / (μ + d) ^ 2 + ((K : ℝ) - (N : ℝ)) / d ^ 2 := by
      rw [hsq, Matrix.trace_add, Matrix.trace_smul, Matrix.trace_smul, smul_eq_mul, smul_eq_mul,
        htrPR, htrPp]
      ring
    refine ⟨hinv, htr_mid, htr_sq, ?_⟩
    rw [htr_sq, htr_mid]
    field_simp [ne_of_gt hμ, ne_of_gt hd, ne_of_gt hμd_pos, ne_of_gt hNpos]
    ring
  · intro N K₁ K₂ μ d hN _ hK12 hμ hd
    have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
    have hKlt : (K₁ : ℝ) < (K₂ : ℝ) := by exact_mod_cast hK12
    have h1 : ((K₁ : ℝ) - (N : ℝ)) / (N : ℝ) < ((K₂ : ℝ) - (N : ℝ)) / (N : ℝ) :=
      div_lt_div_of_pos_right (by linarith) hNpos
    have h2 : 0 < (1 + μ / d) ^ 2 := sq_pos_of_pos (by positivity)
    have h3 : 0 < 1 / μ := div_pos one_pos hμ
    have h4 : (((K₁ : ℝ) - (N : ℝ)) / (N : ℝ)) * (1 + μ / d) ^ 2 <
        (((K₂ : ℝ) - (N : ℝ)) / (N : ℝ)) * (1 + μ / d) ^ 2 :=
      mul_lt_mul_of_pos_right h1 h2
    exact mul_lt_mul_of_pos_left (by linarith) h3
  · intro N K _ hKN
    have hNKpos : (0 : ℝ) < (N : ℝ) - (K : ℝ) := by
      have : (K : ℝ) < (N : ℝ) := by exact_mod_cast hKN
      linarith
    rw [div_le_iff₀ hNKpos]
    constructor
    · intro h
      have hreal : (2 * K : ℝ) ≤ (N : ℝ) := by linarith
      exact_mod_cast hreal
    · intro h
      have hreal : (2 * K : ℝ) ≤ (N : ℝ) := by exact_mod_cast h
      linarith
  · exact ⟨by norm_num, by norm_num, by norm_num, by norm_num⟩

theorem thm_f5_4_concrete_rank_deficient_witness :
    ∃ (X : Matrix (Fin 1) (Fin 2) ℝ) (ΔW : Matrix (Fin 1) (Fin 2) ℝ),
      Module.finrank ℝ (LinearMap.ker (Matrix.toLin' (empiricalHessian X))) = 1 ∧
      matFrobSq ΔW = 1 ∧
      quadWeightLoss ΔW (empiricalHessian X) = 0 ∧
      quadWeightLoss ΔW (1 : Matrix (Fin 2) (Fin 2) ℝ) = 1 ∧
      (1 : Matrix (Fin 2) (Fin 2) ℝ).trace /
        (Module.finrank ℝ (LinearMap.ker (Matrix.toLin' (empiricalHessian X))) : ℝ) = 2 := by
  let X : Matrix (Fin 1) (Fin 2) ℝ := !![1, 0]
  let ΔW : Matrix (Fin 1) (Fin 2) ℝ := !![0, 1]
  have hH_eq : empiricalHessian X = !![1, 0; 0, 0] := by
    ext i j; fin_cases i <;> fin_cases j <;>
      simp [empiricalHessian, X, Matrix.mul_apply]
  have hker_dim : Module.finrank ℝ (LinearMap.ker (Matrix.toLin' (empiricalHessian X))) = 1 := by
    have hspec := thm_f5_1_empirical_hessian_nullspace_dim_lower_bound (by norm_num : 1 ≤ 1) X
    have hlb : 1 ≤ Module.finrank ℝ (LinearMap.ker (Matrix.toLin' (empiricalHessian X))) := by
      have := hspec.2.2.2.1; omega
    have hnot_top : LinearMap.ker (Matrix.toLin' (empiricalHessian X)) ≠ ⊤ := by
      intro htop
      have hmem : (![1, 0] : Fin 2 → ℝ) ∈ LinearMap.ker (Matrix.toLin' (empiricalHessian X)) := by
        rw [htop]; trivial
      simp only [LinearMap.mem_ker, Matrix.toLin'_apply, hH_eq] at hmem
      have h0 := congrFun hmem 0
      simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two] at h0
    have hlt : Module.finrank ℝ (LinearMap.ker (Matrix.toLin' (empiricalHessian X))) < 2 := by
      have h := Submodule.finrank_lt hnot_top
      simpa [Module.finrank_fin_fun] using h
    omega
  refine ⟨X, ΔW, hker_dim, ?_, ?_, ?_, ?_⟩
  · unfold matFrobSq
    simp [ΔW, Fin.sum_univ_two]
  · rw [hH_eq, quadWeightLoss_eq_sum_quad]
    simp [ΔW, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  · rw [quadWeightLoss_eq_sum_quad]
    simp [ΔW, Matrix.one_mulVec, dotProduct, Fin.sum_univ_two]
  · rw [hker_dim]
    simp [Matrix.trace]
