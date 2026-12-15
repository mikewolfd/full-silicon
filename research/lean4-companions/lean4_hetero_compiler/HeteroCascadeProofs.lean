import HeteroCascadeDefs

/-!
# HeteroCascadeProofs
Complete Pure-`Init` Lean 4.36.0 proofs matching every frozen signature in `HeteroCascadeSpec.lean`
(`fs-yyqg` Cluster B).

ZERO Mathlib, ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO `Lean.ofReduceBool`.
Axioms strictly within `[propext, Classical.choice, Quot.sound]`.
-/

namespace HeteroCompiler.Cascade

/-! ## Internal Helpers: `sumFin` & Bilinear Form Algebra -/

private theorem sumFin_zero {n : Nat} : sumFin (fun _ : Fin n => (0 : Rat)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
      simp only [sumFin]
      rw [ih]
      grind

private theorem sumFin_add {n : Nat} (f g : Fin n → Rat) :
    sumFin (fun i => f i + g i) = sumFin f + sumFin g := by
  induction n with
  | zero => simp only [sumFin]; grind
  | succ k ih =>
      simp only [sumFin]
      rw [ih (fun i => f i.succ) (fun i => g i.succ)]
      grind

private theorem sumFin_mul_left {n : Nat} (a : Rat) (f : Fin n → Rat) :
    sumFin (fun i => a * f i) = a * sumFin f := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
      simp only [sumFin]
      rw [ih (fun i => f i.succ)]
      grind

private theorem sumFin_congr {n : Nat} {f g : Fin n → Rat}
    (h : ∀ i : Fin n, f i = g i) : sumFin f = sumFin g := by
  have hfun : f = g := funext h
  rw [hfun]

private theorem sumFin_nonneg {n : Nat} {f : Fin n → Rat}
    (h : ∀ i : Fin n, 0 ≤ f i) : 0 ≤ sumFin f := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
      simp only [sumFin]
      have h0 := h 0
      have hrest := ih (fun i => h i.succ)
      grind

private theorem sumFin_le_sumFin {n : Nat} {f g : Fin n → Rat}
    (h : ∀ i : Fin n, f i ≤ g i) : sumFin f ≤ sumFin g := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
      simp only [sumFin]
      have h0 := h 0
      have hrest := ih (fun i => h i.succ)
      grind

private theorem sumFin_lt_of_le_and_exists_lt {n : Nat} {f g : Fin n → Rat}
    (hle : ∀ i : Fin n, f i ≤ g i)
    (hlt : ∃ i : Fin n, f i < g i) : sumFin f < sumFin g := by
  induction n with
  | zero =>
      rcases hlt with ⟨i, _⟩
      exact Fin.elim0 i
  | succ k ih =>
      simp only [sumFin]
      rcases hlt with ⟨i, hi⟩
      refine Fin.cases ?_ ?_ i hi
      · intro h0
        have hrest : sumFin (fun j : Fin k => f j.succ) ≤ sumFin (fun j : Fin k => g j.succ) :=
          sumFin_le_sumFin (fun j => hle j.succ)
        grind
      · intro j hj
        have h0 := hle 0
        have hrest := ih (fun r => hle r.succ) ⟨j, hj⟩
        grind

private theorem sumFin_comm {m n : Nat} (f : Fin m → Fin n → Rat) :
    sumFin (fun i => sumFin (fun j => f i j)) = sumFin (fun j => sumFin (fun i => f i j)) := by
  induction m with
  | zero =>
      simp only [sumFin]
      symm
      exact sumFin_zero
  | succ k ih =>
      simp only [sumFin]
      rw [ih (fun i j => f i.succ j), ← sumFin_add]

private theorem bilinForm_zero_left {d1 d2 : Nat} (M : Fin d1 → Fin d2 → Rat) (v : Fin d2 → Rat) :
    bilinForm M (vecZero d1) v = 0 := by
  unfold bilinForm vecZero
  have h : (fun i : Fin d1 => sumFin (fun j : Fin d2 => 0 * M i j * v j)) = fun _ => 0 := by
    funext i
    have hinner : (fun j : Fin d2 => (0 : Rat) * M i j * v j) = fun _ => 0 := by
      funext j; grind
    rw [hinner]; exact sumFin_zero
  rw [h]; exact sumFin_zero

private theorem bilinForm_zero_right {d1 d2 : Nat} (M : Fin d1 → Fin d2 → Rat) (u : Fin d1 → Rat) :
    bilinForm M u (vecZero d2) = 0 := by
  unfold bilinForm vecZero
  have h : (fun i : Fin d1 => sumFin (fun j : Fin d2 => u i * M i j * 0)) = fun _ => 0 := by
    funext i
    have hinner : (fun j : Fin d2 => u i * M i j * (0 : Rat)) = fun _ => 0 := by
      funext j; grind
    rw [hinner]; exact sumFin_zero
  rw [h]; exact sumFin_zero

private theorem bilinForm_add_left {d1 d2 : Nat} (M : Fin d1 → Fin d2 → Rat)
    (u1 u2 : Fin d1 → Rat) (v : Fin d2 → Rat) :
    bilinForm M (vecAdd u1 u2) v = bilinForm M u1 v + bilinForm M u2 v := by
  unfold bilinForm vecAdd
  rw [← sumFin_add]
  apply sumFin_congr
  intro i
  rw [← sumFin_add]
  apply sumFin_congr
  intro j; grind

private theorem bilinForm_add_right {d1 d2 : Nat} (M : Fin d1 → Fin d2 → Rat)
    (u : Fin d1 → Rat) (v1 v2 : Fin d2 → Rat) :
    bilinForm M u (vecAdd v1 v2) = bilinForm M u v1 + bilinForm M u v2 := by
  unfold bilinForm vecAdd
  rw [← sumFin_add]
  apply sumFin_congr
  intro i
  rw [← sumFin_add]
  apply sumFin_congr
  intro j; grind

private theorem bilinForm_scale_left {d1 d2 : Nat} (M : Fin d1 → Fin d2 → Rat)
    (t : Rat) (u : Fin d1 → Rat) (v : Fin d2 → Rat) :
    bilinForm M (vecScale t u) v = t * bilinForm M u v := by
  unfold bilinForm vecScale
  rw [← sumFin_mul_left]
  apply sumFin_congr
  intro i
  rw [← sumFin_mul_left]
  apply sumFin_congr
  intro j; grind

private theorem bilinForm_scale_right {d1 d2 : Nat} (M : Fin d1 → Fin d2 → Rat)
    (t : Rat) (u : Fin d1 → Rat) (v : Fin d2 → Rat) :
    bilinForm M u (vecScale t v) = t * bilinForm M u v := by
  unfold bilinForm vecScale
  rw [← sumFin_mul_left]
  apply sumFin_congr
  intro i
  rw [← sumFin_mul_left]
  apply sumFin_congr
  intro j; grind

private theorem quadForm_symm {d : Nat} (H : Fin d → Fin d → Rat) (hsym : IsSymMat H)
    (u v : Fin d → Rat) : quadForm H u v = quadForm H v u := by
  unfold quadForm bilinForm
  rw [sumFin_comm]
  apply sumFin_congr
  intro j
  apply sumFin_congr
  intro i
  rw [hsym i j]; grind

private theorem quadForm_add_expand {d : Nat} (H : Fin d → Fin d → Rat) (hsym : IsSymMat H)
    (u v : Fin d → Rat) :
    quadForm H (vecAdd u v) (vecAdd u v) =
      quadForm H u u + 2 * quadForm H u v + quadForm H v v := by
  unfold quadForm
  rw [bilinForm_add_left, bilinForm_add_right, bilinForm_add_right]
  have hvu : bilinForm H v u = bilinForm H u v := quadForm_symm H hsym v u
  rw [hvu]; grind

private theorem quadForm_psd_cauchy_schwarz {d : Nat} (H : Fin d → Fin d → Rat)
    (hsym : IsSymMat H) (hpsd : IsPSDMat H) (u v : Fin d → Rat) :
    quadForm H u v * quadForm H u v ≤ quadForm H u u * quadForm H v v := by
  let a := quadForm H u u
  let b := quadForm H u v
  let c := quadForm H v v
  have ha : 0 ≤ a := hpsd u
  have hpoly : ∀ t : Rat, 0 ≤ a * (t * t) + 2 * b * t + c := by
    intro t
    have h0 := hpsd (vecAdd (vecScale t u) v)
    rw [quadForm_add_expand H hsym (vecScale t u) v] at h0
    unfold quadForm at h0
    rw [bilinForm_scale_left, bilinForm_scale_right, bilinForm_scale_left] at h0
    change 0 ≤ t * (t * a) + 2 * (t * b) + c at h0
    grind
  by_cases ha0 : a = 0
  · have hb0 : b = 0 := by
      by_cases hb : b = 0
      · exact hb
      · have h2b : 2 * b ≠ 0 := by grind
        have ht := hpoly (-(c + 1) / (2 * b))
        rw [ha0] at ht
        have hcancel : (2 * b) * (-(c + 1) / (2 * b)) = -(c + 1) := by
          rw [Rat.div_def, Rat.mul_comm (-(c + 1)), ← Rat.mul_assoc,
            Rat.mul_inv_cancel (2 * b) h2b, Rat.one_mul]
        grind
    change b * b ≤ a * c
    rw [ha0, hb0]; grind
  · have ht := hpoly (-b / a)
    have hmul1 : a * (-b / a) = -b := by
      rw [Rat.div_def, Rat.mul_comm (-b), ← Rat.mul_assoc, Rat.mul_inv_cancel a ha0, Rat.one_mul]
    have hmul2 : a * (a * ((-b / a) * (-b / a)) + 2 * b * (-b / a) + c) = a * c - b * b := by
      calc a * (a * ((-b / a) * (-b / a)) + 2 * b * (-b / a) + c)
          = (a * (-b / a)) * (a * (-b / a)) + 2 * b * (a * (-b / a)) + a * c := by grind
        _ = (-b) * (-b) + 2 * b * (-b) + a * c := by rw [hmul1]
        _ = a * c - b * b := by grind
    have hnn : 0 ≤ a * (a * ((-b / a) * (-b / a)) + 2 * b * (-b / a) + c) :=
      Rat.mul_nonneg ha ht
    rw [hmul2] at hnn
    change b * b ≤ a * c
    grind

private theorem rat_div_le_iff {a b c : Rat} (hb : 0 < b) : a / b ≤ c ↔ a ≤ c * b := by
  have hb0 : b ≠ 0 := by grind
  constructor
  · intro h
    have hmul : 0 ≤ (c - a / b) * b := Rat.mul_nonneg (by grind) (by grind)
    have hcan : (a / b) * b = a := by
      rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel b hb0, Rat.mul_one]
    grind
  · intro h
    have hinv : 0 < b⁻¹ := Rat.inv_pos.mpr hb
    have hmul : 0 ≤ (c * b - a) * b⁻¹ := Rat.mul_nonneg (by grind) (by grind)
    have hcan : (c * b) * b⁻¹ = c := by
      rw [Rat.mul_assoc, Rat.mul_inv_cancel b hb0, Rat.mul_one]
    rw [Rat.div_def]
    grind

/-! ## Cluster B Theorem Proofs -/

theorem cascaded_hessian_mse_exact_identity_and_envelope
    {d : Nat} (H : Fin d → Fin d → Rat)
    (hsym : IsSymMat H) (hpsd : IsPSDMat H)
    (d4 d2 : Fin d → Rat) (ρ : Rat)
    (hρ : 0 ≤ ρ)
    (hratio : quadForm H d4 d4 ≤ (ρ * ρ) * quadForm H d2 d2) :
    quadForm H (vecAdd d4 d2) (vecAdd d4 d2) =
      quadForm H d4 d4 + 2 * quadForm H d4 d2 + quadForm H d2 d2 ∧
    quadForm H d4 d2 * quadForm H d4 d2 ≤ quadForm H d4 d4 * quadForm H d2 d2 ∧
    quadForm H (vecAdd d4 d2) (vecAdd d4 d2) ≤ (1 + ρ) * (1 + ρ) * quadForm H d2 d2 ∧
    (quadForm H d4 d2 = 0 →
      quadForm H (vecAdd d4 d2) (vecAdd d4 d2) = quadForm H d4 d4 + quadForm H d2 d2 ∧
      quadForm H (vecAdd d4 d2) (vecAdd d4 d2) ≤ (1 + ρ * ρ) * quadForm H d2 d2) := by
  have hexp := quadForm_add_expand H hsym d4 d2
  have hcs := quadForm_psd_cauchy_schwarz H hsym hpsd d4 d2
  have hE2 : 0 ≤ quadForm H d2 d2 := hpsd d2
  have hcross_le : quadForm H d4 d2 ≤ ρ * quadForm H d2 d2 := by
    have hsq : quadForm H d4 d2 * quadForm H d4 d2 ≤ (ρ * quadForm H d2 d2) * (ρ * quadForm H d2 d2) := by
      have h1 : quadForm H d4 d4 * quadForm H d2 d2 ≤ ((ρ * ρ) * quadForm H d2 d2) * quadForm H d2 d2 := by
        have hdiff : 0 ≤ ((ρ * ρ) * quadForm H d2 d2 - quadForm H d4 d4) * quadForm H d2 d2 :=
          Rat.mul_nonneg (by grind) hE2
        grind
      grind
    have hRnn : 0 ≤ ρ * quadForm H d2 d2 := Rat.mul_nonneg hρ hE2
    by_cases hgt : ρ * quadForm H d2 d2 < quadForm H d4 d2
    · have h1 : 0 < (quadForm H d4 d2 - ρ * quadForm H d2 d2) * (quadForm H d4 d2 + ρ * quadForm H d2 d2) :=
        Rat.mul_pos (by grind) (by grind)
      grind
    · grind
  refine ⟨hexp, hcs, ?_, ?_⟩
  · rw [hexp]; grind
  · intro horth
    rw [hexp, horth]
    constructor <;> grind

theorem q4_to_xort2_repack_kl_gate_and_correlated_negctrl
    {d : Nat} (H : Fin d → Fin d → Rat)
    (hsym : IsSymMat H) (hpsd : IsPSDMat H)
    (d4 d2 : Fin d → Rat) (ε_KL : Rat)
    (hE2 : 0 < quadForm H d2 d2)
    (horth : quadForm H d4 d2 = 0) :
    ((quadForm H (vecAdd d4 d2) (vecAdd d4 d2) - quadForm H d2 d2) / quadForm H d2 d2 ≤ ε_KL ↔
      quadForm H d4 d4 ≤ ε_KL * quadForm H d2 d2) ∧
    (quadForm H d4 d4 = ((1 : Rat) / 256) * quadForm H d2 d2 →
      (quadForm H (vecAdd d4 d2) (vecAdd d4 d2) - quadForm H d2 d2) / quadForm H d2 d2 <
        (1 : Rat) / 200) ∧
    (let H1 : Fin 1 → Fin 1 → Rat := fun _ _ => 1
     let u4 : Fin 1 → Rat := fun _ => 1
     let u2 : Fin 1 → Rat := fun _ => 16
     IsSymMat H1 ∧ IsPSDMat H1 ∧
     quadForm H1 u4 u4 / quadForm H1 u2 u2 = (1 : Rat) / 256 ∧
     (quadForm H1 (vecAdd u4 u2) (vecAdd u4 u2) - quadForm H1 u2 u2) / quadForm H1 u2 u2 =
       (33 : Rat) / 256 ∧
     (12 : Rat) / 100 <
       (quadForm H1 (vecAdd u4 u2) (vecAdd u4 u2) - quadForm H1 u2 u2) / quadForm H1 u2 u2) := by
  have _ := hpsd d4
  have hexp := quadForm_add_expand H hsym d4 d2
  have hdiff : quadForm H (vecAdd d4 d2) (vecAdd d4 d2) - quadForm H d2 d2 = quadForm H d4 d4 := by
    rw [hexp, horth]; grind
  refine ⟨?_, ?_, ?_⟩
  · rw [hdiff]
    exact rat_div_le_iff hE2
  · intro h256
    rw [hdiff, h256]
    have hE2_ne : quadForm H d2 d2 ≠ 0 := by grind
    have hsimp : (((1 : Rat) / 256) * quadForm H d2 d2) / quadForm H d2 d2 = (1 : Rat) / 256 := by
      rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel _ hE2_ne, Rat.mul_one]
    rw [hsimp]; grind
  · refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · intro _ _; rfl
    · intro v
      have hq : quadForm (fun _ _ : Fin 1 => (1 : Rat)) v v = v 0 * v 0 := by
        unfold quadForm bilinForm
        simp only [sumFin]
        rw [Rat.add_zero, Rat.add_zero, Rat.mul_one]
      rw [hq]
      by_cases h0 : 0 ≤ v 0
      · exact Rat.mul_nonneg h0 h0
      · have hneg : 0 ≤ -v 0 := by grind
        have := Rat.mul_nonneg hneg hneg
        grind
    · have hu4 : quadForm (fun _ _ : Fin 1 => (1 : Rat)) (fun _ => 1) (fun _ => 1) = 1 := by
        unfold quadForm bilinForm; simp only [sumFin]; grind
      have hu2 : quadForm (fun _ _ : Fin 1 => (1 : Rat)) (fun _ => 16) (fun _ => 16) = 256 := by
        unfold quadForm bilinForm; simp only [sumFin]; grind
      rw [hu4, hu2]
    · have hu2 : quadForm (fun _ _ : Fin 1 => (1 : Rat)) (fun _ => 16) (fun _ => 16) = 256 := by
        unfold quadForm bilinForm; simp only [sumFin]; grind
      have huc : quadForm (fun _ _ : Fin 1 => (1 : Rat)) (vecAdd (fun _ => 1) (fun _ => 16))
          (vecAdd (fun _ => 1) (fun _ => 16)) = 289 := by
        unfold quadForm bilinForm vecAdd; simp only [sumFin]; grind
      rw [huc, hu2]; grind
    · have hu2 : quadForm (fun _ _ : Fin 1 => (1 : Rat)) (fun _ => 16) (fun _ => 16) = 256 := by
        unfold quadForm bilinForm; simp only [sumFin]; grind
      have huc : quadForm (fun _ _ : Fin 1 => (1 : Rat)) (vecAdd (fun _ => 1) (fun _ => 16))
          (vecAdd (fun _ => 1) (fun _ => 16)) = 289 := by
        unfold quadForm bilinForm vecAdd; simp only [sumFin]; grind
      rw [huc, hu2]; grind

theorem evopress_two_layer_cross_hessian_sign_cancellation
    {d1 d2 : Nat}
    (H11 : Fin d1 → Fin d1 → Rat)
    (H22 : Fin d2 → Fin d2 → Rat)
    (H12 : Fin d1 → Fin d2 → Rat)
    (u1 u1' : Fin d1 → Rat) (u2 u2' : Fin d2 → Rat) :
    twoLayerLoss H11 H22 H12 u1 u2 -
      (twoLayerLoss H11 H22 H12 u1 (vecZero d2) + twoLayerLoss H11 H22 H12 (vecZero d1) u2) =
      bilinForm H12 u1 u2 ∧
    (twoLayerLoss H11 H22 H12 u1 u2 <
      twoLayerLoss H11 H22 H12 u1 (vecZero d2) + twoLayerLoss H11 H22 H12 (vecZero d1) u2 ↔
      bilinForm H12 u1 u2 < 0) ∧
    (twoLayerLoss H11 H22 H12 u1' u2' - twoLayerLoss H11 H22 H12 u1 u2 <
      (twoLayerLoss H11 H22 H12 u1' (vecZero d2) + twoLayerLoss H11 H22 H12 (vecZero d1) u2') -
      (twoLayerLoss H11 H22 H12 u1 (vecZero d2) + twoLayerLoss H11 H22 H12 (vecZero d1) u2) ↔
      bilinForm H12 u1' u2' < bilinForm H12 u1 u2) ∧
    ((∀ i j, H12 i j = 0) →
      twoLayerLoss H11 H22 H12 u1 u2 =
        twoLayerLoss H11 H22 H12 u1 (vecZero d2) + twoLayerLoss H11 H22 H12 (vecZero d1) u2) := by
  have hdecomp : ∀ (a : Fin d1 → Rat) (b : Fin d2 → Rat),
      twoLayerLoss H11 H22 H12 a (vecZero d2) + twoLayerLoss H11 H22 H12 (vecZero d1) b =
        ((1 : Rat) / 2) * quadForm H11 a a + ((1 : Rat) / 2) * quadForm H22 b b := by
    intro a b
    unfold twoLayerLoss quadForm
    rw [bilinForm_zero_right, bilinForm_zero_left, bilinForm_zero_left, bilinForm_zero_right]
    grind
  have h1 : twoLayerLoss H11 H22 H12 u1 u2 -
      (twoLayerLoss H11 H22 H12 u1 (vecZero d2) + twoLayerLoss H11 H22 H12 (vecZero d1) u2) =
      bilinForm H12 u1 u2 := by
    rw [hdecomp u1 u2]; unfold twoLayerLoss; grind
  have h1' : twoLayerLoss H11 H22 H12 u1' u2' -
      (twoLayerLoss H11 H22 H12 u1' (vecZero d2) + twoLayerLoss H11 H22 H12 (vecZero d1) u2') =
      bilinForm H12 u1' u2' := by
    rw [hdecomp u1' u2']; unfold twoLayerLoss; grind
  refine ⟨h1, ?_, ?_, ?_⟩
  · constructor <;> intro h <;> grind
  · constructor <;> intro h <;> grind
  · intro hH12
    have hzero : bilinForm H12 u1 u2 = 0 := by
      unfold bilinForm
      have h : (fun i : Fin d1 => sumFin (fun j : Fin d2 => u1 i * H12 i j * u2 j)) = fun _ => 0 := by
        funext i
        have hinner : (fun j : Fin d2 => u1 i * H12 i j * u2 j) = fun _ => 0 := by
          funext j; rw [hH12 i j]; grind
        rw [hinner]; exact sumFin_zero
      rw [h]; exact sumFin_zero
    grind

theorem early_trunk_downstream_router_coupling_amplification
    {k : Nat} (w c : Fin (k + 1) → Rat) (γ : Rat)
    (hγ : 0 < γ) (hc : ∀ j : Fin (k + 1), 0 ≤ c j) :
    (∀ l : Fin (k + 1), w l ≤ effectiveTrunkSensitivity w c γ l) ∧
    (∀ l : Fin (k + 1), (∃ j : Fin (k + 1), l.val < j.val ∧ 0 < c j) →
      w l < effectiveTrunkSensitivity w c γ l) ∧
    effectiveTrunkSensitivity w c γ ⟨k, Nat.lt_succ_self k⟩ = w ⟨k, Nat.lt_succ_self k⟩ ∧
    (∀ l1 l2 : Fin (k + 1), l1.val < l2.val →
      downstreamCouplingSum c l2 ≤ downstreamCouplingSum c l1 ∧
      (0 < c l2 → downstreamCouplingSum c l2 < downstreamCouplingSum c l1)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro l
    unfold effectiveTrunkSensitivity downstreamCouplingSum
    have hnn : 0 ≤ sumFin (fun j : Fin (k + 1) => if l.val < j.val then c j else 0) := by
      apply sumFin_nonneg; intro j; split
      · exact hc j
      · grind
    have hmul : 0 ≤ γ * sumFin (fun j : Fin (k + 1) => if l.val < j.val then c j else 0) :=
      Rat.mul_nonneg (by grind) hnn
    grind
  · intro l ⟨j0, hlt, hcj⟩
    unfold effectiveTrunkSensitivity downstreamCouplingSum
    have hpos : (0 : Rat) < sumFin (fun j : Fin (k + 1) => if l.val < j.val then c j else 0) := by
      have hlt_sum : sumFin (fun _ : Fin (k + 1) => (0 : Rat)) <
          sumFin (fun j : Fin (k + 1) => if l.val < j.val then c j else 0) := by
        apply sumFin_lt_of_le_and_exists_lt
        · intro j; split
          · exact hc j
          · grind
        · exact ⟨j0, by simp [hlt, hcj]⟩
      rw [sumFin_zero] at hlt_sum
      exact hlt_sum
    have hmul : 0 < γ * sumFin (fun j : Fin (k + 1) => if l.val < j.val then c j else 0) :=
      Rat.mul_pos hγ hpos
    grind
  · unfold effectiveTrunkSensitivity downstreamCouplingSum
    have hz : (fun j : Fin (k + 1) => if k < j.val then c j else 0) = fun _ => 0 := by
      funext j
      have hnot : ¬ (k < j.val) := by omega
      simp [hnot]
    simp only [hz, sumFin_zero]; grind
  · intro l1 l2 hl12
    unfold downstreamCouplingSum
    have hle_pt : ∀ j : Fin (k + 1),
        (if l2.val < j.val then c j else 0) ≤ (if l1.val < j.val then c j else 0) := by
      intro j
      by_cases h2 : l2.val < j.val
      · have h1 : l1.val < j.val := by omega
        simp [h1, h2]
      · simp only [h2, ↓reduceIte]
        by_cases h1 : l1.val < j.val
        · simp [h1, hc j]
        · simp [h1]
    refine ⟨sumFin_le_sumFin hle_pt, ?_⟩
    intro hc2
    apply sumFin_lt_of_le_and_exists_lt hle_pt
    refine ⟨l2, ?_⟩
    have hnot : ¬ (l2.val < l2.val) := by omega
    simp [hnot, hl12, hc2]

end HeteroCompiler.Cascade
