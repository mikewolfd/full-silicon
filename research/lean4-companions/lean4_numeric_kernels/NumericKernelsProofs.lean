/-
  NumericKernelsProofs.lean
  ==================
  100% Pure-`Init` (ZERO Mathlib) machine-checked proofs for all 20 frozen theorems in
  `NumericKernelsSpec.lean` (Wave-3 Core-1: `U8.1`, `U8.2` + 4 Promoted `S0` `BitVec`/MSL Contracts,
  `U8.3` + Promoted `S0` SWA Scatter, and `U4.1(3)` Division-Free Branching `Tree-WY`).

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import NumericKernelsDefs

open ExactPrelude NumericKernels

/-! ### Shared Pure-`Init` Helpers (`countTrue`, `sumFin`, `prodFin`, `pow2Rat`) -/

private theorem countTrue_congr {n : Nat} {p q : Fin n → Bool} (h : ∀ i, p i = q i) :
    countTrue p = countTrue q := by
  induction n with
  | zero => rfl
  | succ m ih =>
      simp only [countTrue, h 0, ih (fun i => h i.succ)]

private theorem countTrue_mono {n : Nat} {p q : Fin n → Bool}
    (h : ∀ i, p i = true → q i = true) :
    countTrue p ≤ countTrue q := by
  induction n with
  | zero => simp [countTrue]
  | succ m ih =>
      simp only [countTrue]
      have hr := ih (fun i hi => h i.succ hi)
      cases hp : p 0
      · cases q 0 <;> simp <;> omega
      · have hq := h 0 hp
        simp [hq]
        omega

private theorem countTrue_lt_threshold : ∀ (n a : Nat),
    countTrue (fun i : Fin n => decide (i.val < a)) = Nat.min a n
  | 0, _ => by simp [countTrue]
  | n + 1, 0 => by
      simp only [countTrue]
      have h0 : decide ((0 : Fin (n + 1)).val < 0) = false := by simp
      have hr : countTrue (fun i : Fin n => decide (i.succ.val < 0)) = 0 := by
        have h := countTrue_lt_threshold n 0
        have hc : countTrue (fun i : Fin n => decide (i.succ.val < 0)) =
            countTrue (fun i : Fin n => decide (i.val < 0)) :=
          countTrue_congr (fun i => by simp)
        rw [hc, h]
        simp
      simp only [h0, hr, Bool.false_eq_true, ↓reduceIte, Nat.zero_add, Nat.min_def]
      split <;> omega
  | n + 1, a + 1 => by
      simp only [countTrue]
      have h0 : decide ((0 : Fin (n + 1)).val < a + 1) = true := by simp
      have hc : countTrue (fun i : Fin n => decide (i.succ.val < a + 1)) =
          countTrue (fun i : Fin n => decide (i.val < a)) :=
        countTrue_congr (fun i => by simp [Fin.val_succ])
      simp only [h0, ↓reduceIte]
      rw [hc, countTrue_lt_threshold n a]
      simp only [Nat.min_def]; split <;> split <;> omega

private theorem countTrue_range : ∀ (n a b : Nat), a ≤ b →
    countTrue (fun i : Fin n => decide (a ≤ i.val ∧ i.val < b)) = Nat.min b n - Nat.min a n
  | 0, _, _, _ => by simp [countTrue]
  | n + 1, 0, b, _ => by
      have hc : countTrue (fun i : Fin (n + 1) => decide (0 ≤ i.val ∧ i.val < b)) =
          countTrue (fun i : Fin (n + 1) => decide (i.val < b)) :=
        countTrue_congr (fun i => by simp)
      rw [hc, countTrue_lt_threshold (n + 1) b]
      simp [Nat.min_def]
  | n + 1, a + 1, b, hab => by
      cases b with
      | zero => omega
      | succ b' =>
          simp only [countTrue]
          have h0 : decide (a + 1 ≤ (0 : Fin (n + 1)).val ∧ (0 : Fin (n + 1)).val < b' + 1) = false := by
            simp
          have hc : countTrue (fun i : Fin n => decide (a + 1 ≤ i.succ.val ∧ i.succ.val < b' + 1)) =
              countTrue (fun i : Fin n => decide (a ≤ i.val ∧ i.val < b')) :=
            countTrue_congr (fun i => by simp [Fin.val_succ])
          simp only [h0, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
          rw [hc, countTrue_range n a b' (by omega)]
          simp only [Nat.min_def]; split <;> split <;> split <;> split <;> omega

private theorem sumFin_swap : ∀ {m n : Nat} (f : Fin m → Fin n → Rat),
    sumFin (fun i => sumFin (fun j => f i j)) = sumFin (fun j => sumFin (fun i => f i j))
  | 0, n, _ => by
      simp only [sumFin]
      symm
      exact sumFin_const_zero (n := n)
  | m + 1, n, f => by
      simp only [sumFin]
      rw [sumFin_swap (m := m) (n := n) (fun i j => f i.succ j)]
      rw [← sumFin_add]

private theorem sumFin_mul_right {n : Nat} (f : Fin n → Rat) (c : Rat) :
    sumFin (fun i => f i * c) = sumFin f * c := by
  have h1 : sumFin (fun i => f i * c) = sumFin (fun i => c * f i) :=
    sumFin_congr (fun i => by grind)
  rw [h1, sumFin_mul_left]
  grind

private theorem sumFin_single : ∀ {n : Nat} (u : Fin n) (val : Rat),
    sumFin (fun i : Fin n => if i = u then val else 0) = val
  | 0, u, _ => Fin.elim0 u
  | m + 1, u, val => by
      cases u using Fin.cases with
      | zero =>
          simp only [sumFin, ↓reduceIte]
          have hrest : sumFin (fun i : Fin m => if i.succ = (0 : Fin (m + 1)) then val else 0) = 0 := by
            rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun i => by
              have hne : i.succ ≠ (0 : Fin (m + 1)) := Fin.succ_ne_zero i
              simp [hne])]
            exact sumFin_const_zero
          rw [hrest]; grind
      | succ u' =>
          simp only [sumFin]
          have hne0 : (0 : Fin (m + 1)) ≠ u'.succ := (Fin.succ_ne_zero u').symm
          have hc : sumFin (fun i : Fin m => if i.succ = u'.succ then val else 0) =
              sumFin (fun i : Fin m => if i = u' then val else 0) :=
            sumFin_congr (fun i => by simp [Fin.succ_inj])
          simp only [hne0, ↓reduceIte]
          rw [hc, sumFin_single u' val]
          grind

private theorem sumFin_single_rev {n : Nat} (u : Fin n) (val : Rat) :
    sumFin (fun i : Fin n => if u = i then val else 0) = val := by
  have hc : sumFin (fun i : Fin n => if u = i then val else 0) =
      sumFin (fun i : Fin n => if i = u then val else 0) :=
    sumFin_congr (fun i => by
      by_cases h : i = u
      · subst h; simp
      · have h' : u ≠ i := fun heq => h heq.symm
        simp [h, h'])
  rw [hc, sumFin_single]

private theorem sumFin_le_of_nonneg : ∀ {n : Nat} (f : Fin n → Rat) (j : Fin n),
    (∀ i, 0 ≤ f i) → f j ≤ sumFin f
  | 0, _, j, _ => Fin.elim0 j
  | m + 1, f, j, hf => by
      cases j using Fin.cases with
      | zero =>
          simp only [sumFin]
          have hr := sumFin_nonneg (fun k => hf k.succ)
          grind
      | succ k =>
          simp only [sumFin]
          have h0 := hf 0
          have hr := sumFin_le_of_nonneg (fun r => f r.succ) k (fun r => hf r.succ)
          grind

private theorem sumFin_const : ∀ (n : Nat) (c : Rat),
    sumFin (fun (_ : Fin n) => c) = (n : Rat) * c
  | 0, _ => by simp [sumFin]
  | m + 1, c => by
      simp only [sumFin, sumFin_const m c]
      grind

private theorem prodFin_const_one : ∀ (n : Nat),
    prodFin (fun (_ : Fin n) => (1 : Rat)) = 1
  | 0 => rfl
  | m + 1 => by simp [prodFin, prodFin_const_one m]

private theorem prodFin_congr : ∀ {n : Nat} {f g : Fin n → Rat},
    (∀ i, f i = g i) → prodFin f = prodFin g
  | 0, _, _, _ => rfl
  | m + 1, _, _, h => by simp only [prodFin, h 0, prodFin_congr (fun i => h i.succ)]

private theorem rat_natCast_pos {n : Nat} (h : 0 < n) : (0 : Rat) < (n : Rat) := by
  change ((0 : Nat) : Rat) < (n : Rat)
  exact Rat.natCast_lt_natCast.mpr h

private theorem pow2Rat_pos (n : Nat) : (0 : Rat) < pow2Rat n := by
  unfold pow2Rat
  exact rat_natCast_pos (Nat.two_pow_pos n)

private theorem pow2Rat_ne_zero (n : Nat) : pow2Rat n ≠ 0 := by
  have h := pow2Rat_pos n; grind

private theorem pow2Rat_add (a b : Nat) : pow2Rat (a + b) = pow2Rat a * pow2Rat b := by
  unfold pow2Rat
  rw [Nat.pow_add]
  grind

private theorem rabs_mul (x y : Rat) : rabs (x * y) = rabs x * rabs y := by
  unfold rabs
  by_cases hx : 0 ≤ x <;> by_cases hy : 0 ≤ y
  · have hxy : 0 ≤ x * y := Rat.mul_nonneg hx hy
    simp [hx, hy, hxy]
  · have hy' : 0 ≤ -y := by grind
    have hxy : 0 ≤ x * (-y) := Rat.mul_nonneg hx hy'
    by_cases h0 : x = 0
    · simp [h0]
    · have hneg : ¬ (0 ≤ x * y) := by
        have hx' : 0 < x := by grind
        have hy'' : 0 < -y := by grind
        have hpos := Rat.mul_pos hx' hy''
        grind
      simp [hx, hy, hneg]; grind
  · have hx' : 0 ≤ -x := by grind
    by_cases h0 : y = 0
    · simp [h0]
    · have hneg : ¬ (0 ≤ x * y) := by
        have hx'' : 0 < -x := by grind
        have hy' : 0 < y := by grind
        have hpos := Rat.mul_pos hx'' hy'
        grind
      simp [hx, hy, hneg]; grind
  · have hx' : 0 ≤ -x := by grind
    have hy' : 0 ≤ -y := by grind
    have hpos : 0 ≤ (-x) * (-y) := Rat.mul_nonneg hx' hy'
    have hxy : 0 ≤ x * y := by grind
    simp [hx, hy, hxy]; grind

private theorem rabs_add_le (x y : Rat) : rabs (x + y) ≤ rabs x + rabs y := by
  unfold rabs; split <;> split <;> split <;> grind

private theorem rabs_sumFin_le : ∀ {n : Nat} (f : Fin n → Rat),
    rabs (sumFin f) ≤ sumFin (fun i => rabs (f i))
  | 0, _ => by simp [sumFin, rabs]
  | m + 1, f => by
      simp only [sumFin]
      have h1 := rabs_add_le (f 0) (sumFin (fun i => f i.succ))
      have h2 := rabs_sumFin_le (fun i => f i.succ)
      grind

private theorem rat_div_mul_cancel_right {a b : Rat} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [Rat.mul_comm]; exact rat_mul_div_cancel hb

private theorem rat_mul_inv (a b : Rat) (ha : a ≠ 0) (hb : b ≠ 0) :
    (a * b)⁻¹ = b⁻¹ * a⁻¹ := by
  have hab : a * b ≠ 0 := by
    intro h
    have h1 : a⁻¹ * (a * b) = 0 := by rw [h]; grind
    have h2 : a⁻¹ * (a * b) = b := by
      rw [← Rat.mul_assoc, Rat.inv_mul_cancel a ha, Rat.one_mul]
    exact hb (h2.symm.trans h1)
  have hL : (a * b) * (a * b)⁻¹ = 1 := Rat.mul_inv_cancel (a * b) hab
  have hR : (a * b) * (b⁻¹ * a⁻¹) = 1 := by
    calc (a * b) * (b⁻¹ * a⁻¹) = a * ((b * b⁻¹) * a⁻¹) := by grind
      _ = a * (1 * a⁻¹) := by rw [Rat.mul_inv_cancel b hb]
      _ = a * a⁻¹ := by grind
      _ = 1 := Rat.mul_inv_cancel a ha
  have h1 : (a * b)⁻¹ = (a * b)⁻¹ * ((a * b) * (b⁻¹ * a⁻¹)) := by rw [hR]; grind
  have h2 : (a * b)⁻¹ * ((a * b) * (b⁻¹ * a⁻¹)) = ((a * b)⁻¹ * (a * b)) * (b⁻¹ * a⁻¹) := by grind
  rw [h1, h2, Rat.inv_mul_cancel (a * b) hab, Rat.one_mul]

private theorem rat_lt_div_iff {a b c : Rat} (hc : 0 < c) : a < b / c ↔ a * c < b := by
  have hne : c ≠ 0 := by grind
  constructor
  · intro h
    have h1 : 0 < (b / c - a) * c := Rat.mul_pos (by grind) hc
    have h2 : (b / c) * c = b := rat_div_mul_cancel_right hne
    grind
  · intro h
    have h1 : 0 < (b - a * c) * (1 / c) := by
      have hinv : 0 < (1 : Rat) / c := by
        by_cases hpos : 0 < (1 : Rat) / c
        · exact hpos
        · have hm : 0 ≤ (-((1 : Rat) / c)) * c := Rat.mul_nonneg (by grind) (by grind)
          have hc1 : ((1 : Rat) / c) * c = 1 := rat_div_mul_cancel_right hne
          grind
      exact Rat.mul_pos (by grind) hinv
    have h2 : (a * c) * ((1 : Rat) / c) = a := by
      have hc1 : c * ((1 : Rat) / c) = 1 := rat_mul_div_cancel hne
      calc (a * c) * ((1 : Rat) / c) = a * (c * ((1 : Rat) / c)) := by grind
        _ = a * 1 := by rw [hc1]
        _ = a := by grind
    have h3 : b * ((1 : Rat) / c) = b / c := by
      rw [Rat.div_def, Rat.div_def]; grind
    grind

private theorem rat_le_div_iff {a b c : Rat} (hc : 0 < c) : a ≤ b / c ↔ a * c ≤ b := by
  have hne : c ≠ 0 := by grind
  constructor
  · intro h
    have h1 : 0 ≤ (b / c - a) * c := Rat.mul_nonneg (by grind) (by grind)
    have h2 : (b / c) * c = b := rat_div_mul_cancel_right hne
    grind
  · intro h
    by_cases heq : a * c = b
    · have : a = b / c := by
        calc a = (a * c) / c := by
              rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel c hne, Rat.mul_one]
          _ = b / c := by rw [heq]
      grind
    · have hlt : a * c < b := by grind
      have := (rat_lt_div_iff hc).mpr hlt
      grind

private theorem rat_div_lt_iff {a b c : Rat} (hc : 0 < c) : b / c < a ↔ b < a * c := by
  have h1 := rat_le_div_iff (a := a) (b := b) hc
  grind

private theorem rat_div_le_iff {a b c : Rat} (hc : 0 < c) : b / c ≤ a ↔ b ≤ a * c := by
  have h1 := rat_lt_div_iff (a := a) (b := b) hc
  grind

/-! ### Group 1: `U8.1` — `ceil_f16`, Perturbed Top-$K$, Rerank Ceiling & $\ell_2/\ell_1$ Crest Iff -/

theorem thm_u8_1_ceil_f16_soundness_and_rtn_counterexample :
    (∀ Δ x : Rat, 0 < Δ → x ≤ ceilGrid Δ x ∧ ceilGrid Δ x < x + Δ) ∧
    (∀ Δ s_true s_hat r τ : Rat, 0 < Δ → s_true ≤ s_hat + r →
      s_hat + ceilGrid Δ r < τ → s_true < τ) ∧
    (∀ Δ : Rat, 0 < Δ → ∀ k : Int, ∀ x : Rat,
      (k : Rat) * Δ < x → x < ((k : Rat) + (1 : Rat) / 2) * Δ → rtnGrid Δ x < x) ∧
    (∃ x s_hat τ : Rat,
      let Δ : Rat := (1 : Rat) / 1024
      rtnGrid Δ x < x ∧ s_hat + rtnGrid Δ x < τ ∧ τ ≤ s_hat + x) := by
  have hceil : ∀ Δ x : Rat, 0 < Δ → x ≤ ceilGrid Δ x ∧ ceilGrid Δ x < x + Δ := by
    intro Δ x hΔ
    unfold ceilGrid qCeil
    have hfl1 : (((-(x / Δ)).floor : Int) : Rat) ≤ -(x / Δ) := Rat.floor_le (-(x / Δ))
    have hfl2 : -(x / Δ) < ((((-(x / Δ)).floor + 1 : Int) : Rat)) := Rat.lt_floor_add_one (-(x / Δ))
    have hneg_cast : ((-((-(x / Δ)).floor) : Int) : Rat) = -(((-(x / Δ)).floor : Int) : Rat) := by
      have hz : ((-((-(x / Δ)).floor) : Int) + (-(x / Δ)).floor : Int) = 0 := by omega
      have hz' : (((-((-(x / Δ)).floor) : Int) + (-(x / Δ)).floor : Int) : Rat) = 0 := by
        rw [hz]; rfl
      grind
    have hq1 : x / Δ ≤ ((-((-(x / Δ)).floor) : Int) : Rat) := by rw [hneg_cast]; grind
    have hq2 : ((-((-(x / Δ)).floor) : Int) : Rat) < x / Δ + 1 := by rw [hneg_cast]; grind
    have hmul1 : (x / Δ) * Δ ≤ ((-((-(x / Δ)).floor) : Int) : Rat) * Δ := by
      have hd := Rat.mul_nonneg (by grind : 0 ≤ ((-((-(x / Δ)).floor) : Int) : Rat) - x / Δ) (by grind : 0 ≤ Δ)
      grind
    have hmul2 : ((-((-(x / Δ)).floor) : Int) : Rat) * Δ < (x / Δ + 1) * Δ := by
      have hd := Rat.mul_pos (by grind : 0 < (x / Δ + 1) - ((-((-(x / Δ)).floor) : Int) : Rat)) hΔ
      grind
    have hcancel : (x / Δ) * Δ = x := rat_div_mul_cancel_right (by grind)
    grind
  refine ⟨hceil, ?_, ?_, ?_⟩
  · intro Δ s_true s_hat r τ hΔ hle hlt
    have hr := (hceil Δ r hΔ).1
    grind
  · intro Δ hΔ k x hlo hhi
    unfold rtnGrid qRoundEven
    dsimp only
    have hlo' : (k : Rat) < x / Δ := (rat_lt_div_iff hΔ).mpr hlo
    have hhi' : x / Δ < (k : Rat) + (1 : Rat) / 2 := (rat_div_lt_iff hΔ).mpr hhi
    have hfl : (x / Δ).floor = k := rat_floor_eq_of_bounds (by grind) (by grind)
    rw [hfl]
    have hfrac : x / Δ - (k : Rat) < (1 : Rat) / 2 := by grind
    simp only [hfrac, ↓reduceIte]
    exact hlo
  · refine ⟨1 + (1 : Rat) / 4096, 0, 1 + (1 : Rat) / 8192, ?_⟩
    dsimp only
    have hrtn : rtnGrid ((1 : Rat) / 1024) (1 + (1 : Rat) / 4096) = 1 := by
      unfold rtnGrid qRoundEven
      dsimp only
      have hdiv : (1 + (1 : Rat) / 4096) / ((1 : Rat) / 1024) = 1024 + (1 : Rat) / 4 := by grind
      rw [hdiv]
      rw [rat_floor_eq_of_bounds (k := 1024) (by grind) (by grind)]
      have hfrac : (1024 : Rat) + (1 : Rat) / 4 - ((1024 : Int) : Rat) < (1 : Rat) / 2 := by grind
      simp only [hfrac, ↓reduceIte]
      grind
    rw [hrtn]
    grind

theorem thm_u8_1_perturbed_topk_boundary_band {N K : Nat}
    (hK1 : 1 ≤ K) (hKN : K ≤ N)
    (s s_hat ε : Fin N → Rat)
    (herr : ∀ i : Fin N, rabs (s_hat i - s i) ≤ ε i) :
    (∀ (S_lo : Fin N → Bool) (τ_K : Rat),
      K ≤ countTrue S_lo →
      (∀ i : Fin N, S_lo i = true → τ_K ≤ s_hat i - ε i) →
      (∀ j : Fin N, s_hat j + ε j < τ_K → K ≤ strictAboveCount s j) ∧
      (∀ i : Fin N, strictAboveCount s i < K →
        τ_K ≤ s_hat i + ε i ∧ boundaryPolish s s_hat ε τ_K i = s i) ∧
      (∀ i : Fin N,
        strictAboveCount (boundaryPolish s s_hat ε τ_K) i < K ↔ strictAboveCount s i < K)) ∧
    (∀ (S_hat : Fin N → Bool) (τ_K_hat ε_max : Rat),
      K ≤ countTrue S_hat →
      (∀ i : Fin N, S_hat i = true → τ_K_hat ≤ s_hat i) →
      (∀ i : Fin N, ε i ≤ ε_max) →
      ∀ i : Fin N,
        strictAboveCount (boundaryPolish s s_hat ε (τ_K_hat - ε_max)) i < K ↔
          strictAboveCount s i < K) := by
  have _ := hK1
  have _ := hKN
  have hbound : ∀ i : Fin N, s_hat i - ε i ≤ s i ∧ s i ≤ s_hat i + ε i := by
    intro i
    have h := herr i
    unfold rabs at h
    split at h <;> grind
  have hpartA : ∀ (S_lo : Fin N → Bool) (τ_K : Rat),
      K ≤ countTrue S_lo →
      (∀ i : Fin N, S_lo i = true → τ_K ≤ s_hat i - ε i) →
      (∀ j : Fin N, s_hat j + ε j < τ_K → K ≤ strictAboveCount s j) ∧
      (∀ i : Fin N, strictAboveCount s i < K →
        τ_K ≤ s_hat i + ε i ∧ boundaryPolish s s_hat ε τ_K i = s i) ∧
      (∀ i : Fin N,
        strictAboveCount (boundaryPolish s s_hat ε τ_K) i < K ↔ strictAboveCount s i < K) := by
    intro S_lo τ_K hcard hlo
    have hS_true : ∀ i : Fin N, S_lo i = true → τ_K ≤ s i := by
      intro i hi
      have := hlo i hi
      have := (hbound i).1
      grind
    have hpol_ge : ∀ x : Fin N, τ_K ≤ s x → boundaryPolish s s_hat ε τ_K x = s x := by
      intro x hx
      unfold boundaryPolish
      have hhi : τ_K ≤ s_hat x + ε x := by have := (hbound x).2; grind
      simp [hhi]
    have hpol_lt : ∀ x : Fin N, s x < τ_K → boundaryPolish s s_hat ε τ_K x < τ_K := by
      intro x hx
      unfold boundaryPolish
      split
      · exact hx
      · grind
    have hS_pol : ∀ i : Fin N, S_lo i = true → τ_K ≤ boundaryPolish s s_hat ε τ_K i := by
      intro i hi
      have hsi := hS_true i hi
      rw [hpol_ge i hsi]
      exact hsi
    have hprune : ∀ j : Fin N, s_hat j + ε j < τ_K → K ≤ strictAboveCount s j := by
      intro j hj
      have hsj : s j < τ_K := by have := (hbound j).2; grind
      have hle : countTrue S_lo ≤ strictAboveCount s j := by
        unfold strictAboveCount
        apply countTrue_mono
        intro i hi
        have hsi := hS_true i hi
        simp only [decide_eq_true_eq]
        grind
      omega
    have htop_band : ∀ i : Fin N, strictAboveCount s i < K →
        τ_K ≤ s_hat i + ε i ∧ boundaryPolish s s_hat ε τ_K i = s i := by
      intro i hi
      have hge : τ_K ≤ s_hat i + ε i := by
        by_cases hle : τ_K ≤ s_hat i + ε i
        · exact hle
        · have hlt' : s_hat i + ε i < τ_K := by grind
          have := hprune i hlt'
          omega
      exact ⟨hge, by unfold boundaryPolish; simp [hge]⟩
    refine ⟨hprune, htop_band, ?_⟩
    intro i
    by_cases hsi : s i < τ_K
    · have h1 : K ≤ strictAboveCount s i := by
        have hle : countTrue S_lo ≤ strictAboveCount s i := by
          unfold strictAboveCount
          apply countTrue_mono
          intro r hr
          have hsr := hS_true r hr
          simp only [decide_eq_true_eq]
          grind
        omega
      have h2 : K ≤ strictAboveCount (boundaryPolish s s_hat ε τ_K) i := by
        have hpi := hpol_lt i hsi
        have hle : countTrue S_lo ≤ strictAboveCount (boundaryPolish s s_hat ε τ_K) i := by
          unfold strictAboveCount
          apply countTrue_mono
          intro r hr
          have hpr := hS_pol r hr
          simp only [decide_eq_true_eq]
          grind
        omega
      constructor <;> intro h <;> omega
    · have hsi' : τ_K ≤ s i := by grind
      have hpi : boundaryPolish s s_hat ε τ_K i = s i := hpol_ge i hsi'
      have heq : strictAboveCount (boundaryPolish s s_hat ε τ_K) i = strictAboveCount s i := by
        unfold strictAboveCount
        apply countTrue_congr
        intro r
        rw [hpi]
        by_cases hsr : s r < τ_K
        · have hpr := hpol_lt r hsr
          have h1 : ¬ (s i < boundaryPolish s s_hat ε τ_K r) := by grind
          have h2 : ¬ (s i < s r) := by grind
          simp [h1, h2]
        · have hsr' : τ_K ≤ s r := by grind
          rw [hpol_ge r hsr']
      rw [heq]
  refine ⟨hpartA, ?_⟩
  intro S_hat τ_K_hat ε_max hcard hhat hmax
  have hlo : ∀ i : Fin N, S_hat i = true → τ_K_hat - ε_max ≤ s_hat i - ε i := by
    intro i hi
    have h1 := hhat i hi
    have h2 := hmax i
    grind
  exact (hpartA S_hat (τ_K_hat - ε_max) hcard hlo).2.2

theorem thm_u8_1_stage2_rerank_recall_ceiling (k m R : Nat)
    (hk : 1 ≤ k) (hR : k + m < R)
    (ε_q δ : Rat) (hε : 0 < ε_q) (hδ0 : 0 < δ) (hδ : δ < 2 * ε_q) :
    ∃ s s_hat : Fin R → Rat,
      (∀ i j : Fin R, i.val < k → k ≤ j.val → s j < s i) ∧
      (∀ i : Fin R, i.val < k → s i = δ) ∧
      (∀ j : Fin R, k ≤ j.val → j.val < k + m → s j = 0) ∧
      (∀ i : Fin R, rabs (s_hat i - s i) ≤ ε_q) ∧
      countTrue (fun i : Fin R => decide (strictAboveCount s_hat i < k)) = k ∧
      ((countTrue (fun i : Fin R =>
          decide (i.val < k ∧ strictAboveCount s_hat i < k)) : Rat) / (k : Rat)) =
        1 - ((Nat.min k m : Nat) : Rat) / (k : Rat) := by
  let t : Nat := Nat.min k m
  have ht_le_k : t ≤ k := Nat.min_le_left k m
  have ht_le_m : t ≤ m := Nat.min_le_right k m
  let s : Fin R → Rat := fun i =>
    if i.val < k then δ else if i.val < k + m then 0 else -4 * ε_q
  let s_hat : Fin R → Rat := fun i =>
    if i.val < t then δ - ε_q
    else if i.val < k then δ + ε_q
    else if i.val < k + t then ε_q
    else s i
  have hchar : ∀ i : Fin R, strictAboveCount s_hat i < k ↔ (t ≤ i.val ∧ i.val < k + t) := by
    intro i
    by_cases h1 : i.val < t
    · have hi_val : s_hat i = δ - ε_q := by simp [s_hat, h1]
      have hcnt : countTrue (fun r : Fin R => decide (t ≤ r.val ∧ r.val < k + t)) ≤
          strictAboveCount s_hat i := by
        unfold strictAboveCount
        apply countTrue_mono
        intro r hr
        simp only [decide_eq_true_eq] at hr ⊢
        rw [hi_val]
        have hnot1 : ¬ r.val < t := by omega
        by_cases hrk : r.val < k
        · have : s_hat r = δ + ε_q := by simp [s_hat, hnot1, hrk]
          rw [this]; grind
        · have : s_hat r = ε_q := by simp [s_hat, hnot1, hrk, hr.2]
          rw [this]; grind
      rw [countTrue_range R t (k + t) (by omega)] at hcnt
      have hmin1 : Nat.min (k + t) R = k + t := Nat.min_eq_left (by omega)
      have hmin2 : Nat.min t R = t := Nat.min_eq_left (by omega)
      rw [hmin1, hmin2] at hcnt
      constructor <;> intro h <;> omega
    · by_cases h2 : i.val < k
      · have hi_val : s_hat i = δ + ε_q := by simp [s_hat, h1, h2]
        have hzero : strictAboveCount s_hat i = 0 := by
          unfold strictAboveCount
          have hc : countTrue (fun r : Fin R => decide (s_hat i < s_hat r)) =
              countTrue (fun r : Fin R => decide (r.val < 0)) := by
            apply countTrue_congr
            intro r
            rw [hi_val]
            have hle : s_hat r ≤ δ + ε_q := by
              dsimp only [s_hat, s]
              by_cases r1 : r.val < t
              · simp [r1]; grind
              · by_cases r2 : r.val < k
                · simp [r1, r2]
                · by_cases r3 : r.val < k + t
                  · simp [r1, r2, r3]; grind
                  · by_cases r4 : r.val < k + m
                    · simp [r1, r2, r3, r4]; grind
                    · simp [r1, r2, r3, r4]; grind
            have : ¬ (δ + ε_q < s_hat r) := by grind
            simp [this]
          rw [hc, countTrue_lt_threshold]; simp
        rw [hzero]
        constructor <;> intro _ <;> omega
      · by_cases h3 : i.val < k + t
        · have hi_val : s_hat i = ε_q := by simp [s_hat, h1, h2, h3]
          have hle : strictAboveCount s_hat i ≤
              countTrue (fun r : Fin R => decide (t ≤ r.val ∧ r.val < k)) := by
            unfold strictAboveCount
            apply countTrue_mono
            intro r hr
            simp only [decide_eq_true_eq] at hr ⊢
            rw [hi_val] at hr
            by_cases hr1 : r.val < t
            · have : s_hat r = δ - ε_q := by simp [s_hat, hr1]
              rw [this] at hr; grind
            · by_cases hr2 : r.val < k
              · omega
              · by_cases hr3 : r.val < k + t
                · have : s_hat r = ε_q := by simp [s_hat, hr1, hr2, hr3]
                  rw [this] at hr; grind
                · have : s_hat r ≤ 0 := by
                    dsimp only [s_hat, s]
                    simp only [hr1, hr2, hr3, ↓reduceIte]
                    by_cases hr4 : r.val < k + m <;> simp [hr4] <;> grind
                  grind
          rw [countTrue_range R t k (by omega)] at hle
          have hmin1 : Nat.min k R = k := Nat.min_eq_left (by omega)
          have hmin2 : Nat.min t R = t := Nat.min_eq_left (by omega)
          rw [hmin1, hmin2] at hle
          have htpos : 1 ≤ t := by omega
          constructor <;> intro _ <;> omega
        · have hi_le : s_hat i ≤ 0 := by
            dsimp only [s_hat, s]
            simp only [h1, h2, h3, ↓reduceIte]
            by_cases h4 : i.val < k + m <;> simp [h4] <;> grind
          have hcnt : countTrue (fun r : Fin R => decide (t ≤ r.val ∧ r.val < k + t)) ≤
              strictAboveCount s_hat i := by
            unfold strictAboveCount
            apply countTrue_mono
            intro r hr
            simp only [decide_eq_true_eq] at hr ⊢
            have hnot1 : ¬ r.val < t := by omega
            by_cases hrk : r.val < k
            · have : s_hat r = δ + ε_q := by simp [s_hat, hnot1, hrk]
              rw [this]; grind
            · have : s_hat r = ε_q := by simp [s_hat, hnot1, hrk, hr.2]
              rw [this]; grind
          rw [countTrue_range R t (k + t) (by omega)] at hcnt
          have hmin1 : Nat.min (k + t) R = k + t := Nat.min_eq_left (by omega)
          have hmin2 : Nat.min t R = t := Nat.min_eq_left (by omega)
          rw [hmin1, hmin2] at hcnt
          constructor <;> intro h <;> omega
  refine ⟨s, s_hat, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i j hi hj
    have hsi : s i = δ := by simp [s, hi]
    have hsj : s j ≤ 0 := by
      dsimp only [s]
      have hjk : ¬ j.val < k := by omega
      simp only [hjk, ↓reduceIte]
      by_cases hjm : j.val < k + m <;> simp [hjm] <;> grind
    grind
  · intro i hi; simp [s, hi]
  · intro j hjk hjm
    have h1 : ¬ j.val < k := by omega
    simp [s, h1, hjm]
  · intro i
    dsimp only [s_hat, s]
    by_cases h1 : i.val < t
    · have hk' : i.val < k := by omega
      simp only [h1, hk', ↓reduceIte]
      unfold rabs; split <;> grind
    · by_cases h2 : i.val < k
      · simp only [h1, h2, ↓reduceIte]
        unfold rabs; split <;> grind
      · by_cases h3 : i.val < k + t
        · have hm' : i.val < k + m := by omega
          simp only [h1, h2, h3, hm', ↓reduceIte]
          unfold rabs; split <;> grind
        · simp only [h1, h2, h3, ↓reduceIte]
          unfold rabs; split <;> grind
  · have hc1 : countTrue (fun i : Fin R => decide (strictAboveCount s_hat i < k)) =
        countTrue (fun i : Fin R => decide (t ≤ i.val ∧ i.val < k + t)) :=
      countTrue_congr (fun i => by simp [hchar i])
    rw [hc1, countTrue_range R t (k + t) (by omega)]
    simp only [Nat.min_def]; split <;> split <;> omega
  · have hc2 : countTrue (fun i : Fin R => decide (i.val < k ∧ strictAboveCount s_hat i < k)) =
        countTrue (fun i : Fin R => decide (t ≤ i.val ∧ i.val < k)) :=
      countTrue_congr (fun i => by
        have : (i.val < k ∧ strictAboveCount s_hat i < k) ↔ (t ≤ i.val ∧ i.val < k) := by
          rw [hchar i]; omega
        simp [this])
    rw [hc2, countTrue_range R t k (by omega)]
    have hmin_eq : Nat.min k R - Nat.min t R = k - t := by
      simp only [Nat.min_def]; split <;> split <;> omega
    rw [hmin_eq]
    have htk : t ≤ k := ht_le_k
    have hk_ne : (k : Rat) ≠ 0 := by
      have : ((0 : Nat) : Rat) < (k : Rat) := Rat.natCast_lt_natCast.mpr (by omega)
      grind
    have hsub : ((k - t : Nat) : Rat) = (k : Rat) - (t : Rat) := by
      have hadd : (k - t) + t = k := Nat.sub_add_cancel htk
      have hadd' : ((k - t : Nat) : Rat) + (t : Rat) = (k : Rat) := by
        rw [← Rat.natCast_add, hadd]
      grind
    rw [hsub]
    calc ((k : Rat) - (t : Rat)) / (k : Rat)
        = (k : Rat) / (k : Rat) - (t : Rat) / (k : Rat) := by
            rw [Rat.div_def, Rat.div_def, Rat.div_def]; grind
      _ = 1 - (t : Rat) / (k : Rat) := by
            rw [Rat.div_def, Rat.mul_inv_cancel (k : Rat) hk_ne]

theorem thm_u8_1_l2_vs_l1_crest_iff {d : Nat} (h e : Fin d → Rat) (e_inf : Rat) :
    (dot h e * dot h e ≤ normSq h * normSq e) ∧
    ((∀ i : Fin d, rabs (e i) ≤ e_inf) → rabs (dot h e) ≤ l1Norm h * e_inf) ∧
    (0 < normSq h → 0 < normSq e → 0 < e_inf →
      (normSq h * normSq e < (l1Norm h * l1Norm h) * (e_inf * e_inf) ↔
        normSq e / (e_inf * e_inf) < (l1Norm h * l1Norm h) / normSq h)) ∧
    (∀ c : Rat, 0 < c → (∀ i : Fin d, rabs (e i) = c) →
      normSq e = (d : Rat) * (c * c) ∧
      (l1Norm h * l1Norm h) * (c * c) ≤ normSq h * normSq e) ∧
    (∃ h_w e_w : Fin 4 → Rat,
      (∀ i : Fin 4, rabs (e_w i) ≤ 1) ∧
      normSq h_w * normSq e_w < (l1Norm h_w * l1Norm h_w) * (1 * 1)) := by
  refine ⟨cauchy_schwarz h e, ?_, ?_, ?_, ?_⟩
  · intro he
    unfold dot l1Norm
    calc rabs (sumFin (fun i => h i * e i))
        ≤ sumFin (fun i => rabs (h i * e i)) := rabs_sumFin_le _
      _ = sumFin (fun i => rabs (h i) * rabs (e i)) := sumFin_congr (fun i => rabs_mul _ _)
      _ ≤ sumFin (fun i => rabs (h i) * e_inf) := by
          apply sumFin_le_sumFin
          intro i
          have h1 := rabs_nonneg (h i)
          have h2 := he i
          have hd := Rat.mul_nonneg h1 (by grind : 0 ≤ e_inf - rabs (e i))
          grind
      _ = sumFin (fun i => rabs (h i)) * e_inf := sumFin_mul_right _ _
  · intro hh _ he
    have he2 : 0 < e_inf * e_inf := Rat.mul_pos he he
    rw [rat_div_lt_iff he2]
    have hmul : (l1Norm h * l1Norm h) / normSq h * (e_inf * e_inf) =
        ((l1Norm h * l1Norm h) * (e_inf * e_inf)) / normSq h := by
      rw [Rat.div_def, Rat.div_def]; grind
    rw [hmul, rat_lt_div_iff hh]
    grind
  · intro c hc he
    have hne : normSq e = (d : Rat) * (c * c) := by
      unfold normSq dot
      have h1 : sumFin (fun i : Fin d => e i * e i) = sumFin (fun _ : Fin d => c * c) :=
        sumFin_congr (fun i => by rw [← rabs_sq (e i), he i])
      rw [h1, sumFin_const]
    refine ⟨hne, ?_⟩
    have hcs := cauchy_schwarz (fun i : Fin d => rabs (h i)) (fun _ : Fin d => (1 : Rat))
    have hdot : dot (fun i : Fin d => rabs (h i)) (fun _ : Fin d => (1 : Rat)) = l1Norm h := by
      unfold dot l1Norm
      exact sumFin_congr (fun i => by grind)
    have hnh : normSq (fun i : Fin d => rabs (h i)) = normSq h := by
      unfold normSq dot
      exact sumFin_congr (fun i => rabs_sq (h i))
    have hn1 : normSq (fun _ : Fin d => (1 : Rat)) = (d : Rat) := by
      unfold normSq dot
      have := sumFin_const d (1 : Rat)
      have h1 : sumFin (fun _ : Fin d => (1 : Rat) * (1 : Rat)) = sumFin (fun _ : Fin d => (1 : Rat)) :=
        sumFin_congr (fun _ => by grind)
      rw [h1, this]; grind
    rw [hdot, hnh, hn1] at hcs
    rw [hne]
    have hdiff := Rat.mul_nonneg (by grind : 0 ≤ normSq h * (d : Rat) - l1Norm h * l1Norm h)
      (Rat.mul_nonneg (by grind : 0 ≤ c) (by grind : 0 ≤ c))
    grind
  · refine ⟨fun _ => 1, fun i => if i.val = 0 then 1 else 0, ?_, ?_⟩
    · intro i
      by_cases h0 : i.val = 0
      · simp only [h0, ↓reduceIte, rabs]; grind
      · simp only [h0, ↓reduceIte, rabs]; grind
    · have h1 : normSq (fun _ : Fin 4 => (1 : Rat)) = 4 := by
        simp only [normSq, dot, sumFin]; grind
      have h2 : normSq (fun i : Fin 4 => if i.val = 0 then (1 : Rat) else 0) = 1 := by
        simp only [normSq, dot, sumFin]; simp; grind
      have h3 : l1Norm (fun _ : Fin 4 => (1 : Rat)) = 4 := by
        simp only [l1Norm, sumFin, rabs]; grind
      rw [h1, h2, h3]; grind

/-! ### Group 2: `U8.2` Pure-`Init` Core & 4 Promoted `S0` `BitVec`/MSL Contracts -/

/-- Master symbolic ties-to-even characterization for `qRoundEven ((1 - η) * n)` (`n ≥ 1`, `0 ≤ η < 1`). -/
private theorem qRoundEven_decay_even (n : Nat) (hn : 1 ≤ n) (heven : n % 2 = 0)
    (η : Rat) (hη0 : 0 ≤ η) :
    (qRoundEven ((1 - η) * (n : Rat)) = (n : Int) ↔ η ≤ (1 : Rat) / (2 * (n : Rat))) ∧
    (qRoundEven ((1 - η) * (n : Rat)) < (n : Int) ↔ (1 : Rat) / (2 * (n : Rat)) < η) := by
  have hn_pos : (0 : Rat) < (n : Rat) := by
    have : ((0 : Nat) : Rat) < (n : Rat) := Rat.natCast_lt_natCast.mpr (by omega)
    grind
  have h2n_pos : (0 : Rat) < 2 * (n : Rat) := by grind
  have hcast_n : ((n : Int) : Rat) = (n : Rat) := rfl
  have hcast_m1 : (((n : Int) - 1 : Int) : Rat) = (n : Rat) - 1 := by
    rw [Rat.intCast_sub]; rfl
  have hcast_p1 : (((n : Int) + 1 : Int) : Rat) = (n : Rat) + 1 := by
    rw [Rat.intCast_add]; rfl
  have hle_n : qRoundEven ((1 - η) * (n : Rat)) ≤ (n : Int) := by
    have hy : (1 - η) * (n : Rat) ≤ (n : Rat) := by
      have := Rat.mul_nonneg hη0 (by grind : 0 ≤ (n : Rat))
      grind
    have herr := qRoundEven_err_le_half ((1 - η) * (n : Rat))
    unfold rabs at herr
    have hlt : (qRoundEven ((1 - η) * (n : Rat)) : Rat) < (((n : Int) + 1 : Int) : Rat) := by
      rw [hcast_p1]
      split at herr <;> grind
    have hlt' : qRoundEven ((1 - η) * (n : Rat)) < (n : Int) + 1 := Rat.intCast_lt_intCast.mp hlt
    omega
  have heq_iff : qRoundEven ((1 - η) * (n : Rat)) = (n : Int) ↔ η ≤ (1 : Rat) / (2 * (n : Rat)) := by
    constructor
    · intro hq
      by_cases hle : η ≤ (1 : Rat) / (2 * (n : Rat))
      · exact hle
      · have hgt' : (1 : Rat) / (2 * (n : Rat)) < η := by grind
        have hmul : (1 : Rat) < η * (2 * (n : Rat)) := (rat_div_lt_iff h2n_pos).mp hgt'
        have hy_lt : (1 - η) * (n : Rat) < (n : Rat) - (1 : Rat) / 2 := by grind
        have herr := qRoundEven_err_le_half ((1 - η) * (n : Rat))
        rw [hq, hcast_n] at herr
        unfold rabs at herr
        split at herr <;> grind
    · intro hle
      have hmul : η * (2 * (n : Rat)) ≤ 1 := (rat_le_div_iff h2n_pos).mp hle
      have hy_ge : (n : Rat) - (1 : Rat) / 2 ≤ (1 - η) * (n : Rat) := by grind
      have hy_le : (1 - η) * (n : Rat) ≤ (n : Rat) := by
        have := Rat.mul_nonneg hη0 (by grind : 0 ≤ (n : Rat))
        grind
      by_cases h0 : η = 0
      · rw [h0]
        have hy : (1 - (0 : Rat)) * (n : Rat) = ((n : Int) : Rat) := by rw [hcast_n]; grind
        rw [hy]
        unfold qRoundEven
        dsimp only
        rw [rat_floor_eq_of_bounds (k := (n : Int)) (by grind) (by grind)]
        have hf : ((n : Int) : Rat) - ((n : Int) : Rat) < (1 : Rat) / 2 := by grind
        simp [hf]
      · have hηp : 0 < η := by grind
        have hy_lt : (1 - η) * (n : Rat) < (n : Rat) := by
          have := Rat.mul_pos hηp hn_pos
          grind
        have hfl : ((1 - η) * (n : Rat)).floor = (n : Int) - 1 := by
          apply rat_floor_eq_of_bounds <;> rw [hcast_m1] <;> grind
        unfold qRoundEven
        dsimp only
        rw [hfl]
        by_cases htie : (1 - η) * (n : Rat) = (n : Rat) - (1 : Rat) / 2
        · have h1 : ¬ ((1 - η) * (n : Rat) - (((n : Int) - 1 : Int) : Rat) < (1 : Rat) / 2) := by
            rw [htie, hcast_m1]; grind
          have h2 : ¬ ((1 : Rat) / 2 < (1 - η) * (n : Rat) - (((n : Int) - 1 : Int) : Rat)) := by
            rw [htie, hcast_m1]; grind
          have hmod : ((n : Int) - 1) % 2 ≠ 0 := by omega
          simp only [h1, h2, hmod, ↓reduceIte]
          omega
        · have hgt : (1 : Rat) / 2 < (1 - η) * (n : Rat) - (((n : Int) - 1 : Int) : Rat) := by
            rw [hcast_m1]; grind
          have h1 : ¬ ((1 - η) * (n : Rat) - (((n : Int) - 1 : Int) : Rat) < (1 : Rat) / 2) := by grind
          simp only [h1, hgt, ↓reduceIte]
          omega
  refine ⟨heq_iff, ?_⟩
  constructor
  · intro hlt
    by_cases hgt : (1 : Rat) / (2 * (n : Rat)) < η
    · exact hgt
    · have := heq_iff.mpr (by grind)
      omega
  · intro hgt
    have hne : qRoundEven ((1 - η) * (n : Rat)) ≠ (n : Int) := by
      intro heq
      have := heq_iff.mp heq
      grind
    omega

private theorem qRoundEven_decay_odd (n : Nat) (hn : 1 ≤ n) (hodd : n % 2 = 1)
    (η : Rat) (hη0 : 0 ≤ η) :
    (qRoundEven ((1 - η) * (n : Rat)) = (n : Int) ↔ η < (1 : Rat) / (2 * (n : Rat))) ∧
    (qRoundEven ((1 - η) * (n : Rat)) < (n : Int) ↔ (1 : Rat) / (2 * (n : Rat)) ≤ η) := by
  have hn_pos : (0 : Rat) < (n : Rat) := by
    have : ((0 : Nat) : Rat) < (n : Rat) := Rat.natCast_lt_natCast.mpr (by omega)
    grind
  have h2n_pos : (0 : Rat) < 2 * (n : Rat) := by grind
  have hcast_n : ((n : Int) : Rat) = (n : Rat) := rfl
  have hcast_m1 : (((n : Int) - 1 : Int) : Rat) = (n : Rat) - 1 := by
    rw [Rat.intCast_sub]; rfl
  have hcast_p1 : (((n : Int) + 1 : Int) : Rat) = (n : Rat) + 1 := by
    rw [Rat.intCast_add]; rfl
  have hle_n : qRoundEven ((1 - η) * (n : Rat)) ≤ (n : Int) := by
    have hy : (1 - η) * (n : Rat) ≤ (n : Rat) := by
      have := Rat.mul_nonneg hη0 (by grind : 0 ≤ (n : Rat))
      grind
    have herr := qRoundEven_err_le_half ((1 - η) * (n : Rat))
    unfold rabs at herr
    have hlt : (qRoundEven ((1 - η) * (n : Rat)) : Rat) < (((n : Int) + 1 : Int) : Rat) := by
      rw [hcast_p1]
      split at herr <;> grind
    have hlt' : qRoundEven ((1 - η) * (n : Rat)) < (n : Int) + 1 := Rat.intCast_lt_intCast.mp hlt
    omega
  have heq_iff : qRoundEven ((1 - η) * (n : Rat)) = (n : Int) ↔ η < (1 : Rat) / (2 * (n : Rat)) := by
    constructor
    · intro hq
      by_cases hlt : η < (1 : Rat) / (2 * (n : Rat))
      · exact hlt
      · have hge' : (1 : Rat) / (2 * (n : Rat)) ≤ η := by grind
        have hmul : (1 : Rat) ≤ η * (2 * (n : Rat)) := (rat_div_le_iff h2n_pos).mp hge'
        by_cases htie : (1 - η) * (n : Rat) = (n : Rat) - (1 : Rat) / 2
        · have heq : (1 - η) * (n : Rat) = (((n : Int) - 1 : Int) : Rat) + (1 : Rat) / 2 := by
            rw [htie, hcast_m1]; grind
          rw [heq, qRoundEven_int_add_half] at hq
          have hmod : ((n : Int) - 1) % 2 = 0 := by omega
          simp only [hmod, ↓reduceIte] at hq
          omega
        · have hy_lt : (1 - η) * (n : Rat) < (n : Rat) - (1 : Rat) / 2 := by grind
          have herr := qRoundEven_err_le_half ((1 - η) * (n : Rat))
          rw [hq, hcast_n] at herr
          unfold rabs at herr
          split at herr <;> grind
    · intro hlt
      have hmul : η * (2 * (n : Rat)) < 1 := (rat_lt_div_iff h2n_pos).mp hlt
      have hy_gt : (n : Rat) - (1 : Rat) / 2 < (1 - η) * (n : Rat) := by grind
      by_cases h0 : η = 0
      · rw [h0]
        have hy : (1 - (0 : Rat)) * (n : Rat) = ((n : Int) : Rat) := by rw [hcast_n]; grind
        rw [hy]
        unfold qRoundEven
        dsimp only
        rw [rat_floor_eq_of_bounds (k := (n : Int)) (by grind) (by grind)]
        have hf : ((n : Int) : Rat) - ((n : Int) : Rat) < (1 : Rat) / 2 := by grind
        simp [hf]
      · have hηp : 0 < η := by grind
        have hy_lt : (1 - η) * (n : Rat) < (n : Rat) := by
          have := Rat.mul_pos hηp hn_pos
          grind
        have hfl : ((1 - η) * (n : Rat)).floor = (n : Int) - 1 := by
          apply rat_floor_eq_of_bounds <;> rw [hcast_m1] <;> grind
        unfold qRoundEven
        dsimp only
        rw [hfl]
        have hgt : (1 : Rat) / 2 < (1 - η) * (n : Rat) - (((n : Int) - 1 : Int) : Rat) := by
          rw [hcast_m1]; grind
        have h1 : ¬ ((1 - η) * (n : Rat) - (((n : Int) - 1 : Int) : Rat) < (1 : Rat) / 2) := by grind
        simp only [h1, hgt, ↓reduceIte]
        omega
  refine ⟨heq_iff, ?_⟩
  constructor
  · intro hlt
    by_cases hge : (1 : Rat) / (2 * (n : Rat)) ≤ η
    · exact hge
    · have := heq_iff.mpr (by grind)
      omega
  · intro hge
    have hne : qRoundEven ((1 - η) * (n : Rat)) ≠ (n : Int) := by
      intro heq
      have := heq_iff.mp heq
      grind
    omega

private theorem pow2_even {k : Nat} (hk : 1 ≤ k) : (2 ^ k) % 2 = 0 := by
  cases k with
  | zero => omega
  | succ j =>
      rw [Nat.pow_succ]
      omega

private theorem pow2_ge_two {k : Nat} (hk : 1 ≤ k) : 2 ≤ 2 ^ k := by
  have := Nat.pow_le_pow_right (by omega : 0 < 2) hk
  simpa using this

private theorem pow2_ge_four {k : Nat} (hk : 2 ≤ k) : 4 ≤ 2 ^ k := by
  have := Nat.pow_le_pow_right (by omega : 0 < 2) hk
  simpa using this

private theorem rat_inv_le_inv_of_le {a b : Rat} (ha : 0 < a) (hab : a ≤ b) :
    (1 : Rat) / b ≤ (1 : Rat) / a := by
  have hb : 0 < b := by grind
  rw [rat_le_div_iff ha]
  have heq : (1 : Rat) / b * a = a / b := by rw [Rat.div_def, Rat.div_def]; grind
  rw [heq, rat_div_le_iff hb]
  grind

private theorem rat_inv_lt_inv_of_lt {a b : Rat} (ha : 0 < a) (hab : a < b) :
    (1 : Rat) / b < (1 : Rat) / a := by
  have hb : 0 < b := by grind
  rw [rat_lt_div_iff ha]
  have heq : (1 : Rat) / b * a = a / b := by rw [Rat.div_def, Rat.div_def]; grind
  rw [heq, rat_div_lt_iff hb]
  grind

theorem thm_u8_2_symbolic_binade_freeze_escape (p : Nat) (hp : 2 ≤ p)
    (η : Rat) (hη0 : 0 ≤ η) (hη1 : η < 1) :
    (qRoundEven ((1 - η) * pow2Rat p) = ((2 ^ p : Nat) : Int) ↔
      η ≤ (1 : Rat) / pow2Rat (p + 1)) ∧
    ((qRoundEven ((1 - η) * pow2Rat p) < ((2 ^ p : Nat) : Int) ∧
      ∀ m : Nat, 2 ^ (p - 1) < m → m ≤ 2 ^ p - 1 →
        qRoundEven ((1 - η) * (m : Rat)) < (m : Int)) ↔
      (1 : Rat) / ((2 ^ p + 2 : Nat) : Rat) ≤ η) ∧
    (qRoundEven ((1 - η) * ((2 ^ p - 1 : Nat) : Rat)) = ((2 ^ p - 1 : Nat) : Int) ↔
      η < (1 : Rat) / ((2 ^ (p + 1) - 2 : Nat) : Rat)) ∧
    (qRoundEven ((1 - η) * pow2Rat (p - 1)) = ((2 ^ (p - 1) : Nat) : Int) ↔
      η ≤ (1 : Rat) / pow2Rat p) ∧
    qRoundEven ((1 - (1 : Rat) / ((2 ^ p + 2 : Nat) : Rat)) * pow2Rat (p - 1)) =
      ((2 ^ (p - 1) : Nat) : Int) ∧
    (η < (1 : Rat) / ((2 ^ p - 2 : Nat) : Rat) →
      ∀ m : Nat, 1 ≤ m → m ≤ 2 ^ (p - 1) - 1 →
        qRoundEven ((1 - η) * (m : Rat)) = (m : Int)) ∧
    (qRoundEven ((1 - η) * ((2 ^ (p - 1) - 1 : Nat) : Rat)) = ((2 ^ (p - 1) - 1 : Nat) : Int) ↔
      η < (1 : Rat) / ((2 ^ p - 2 : Nat) : Rat)) := by
  have _ := hη1
  have hp2 : 4 ≤ 2 ^ p := pow2_ge_four hp
  have hpm1_ge : 1 ≤ p - 1 := by omega
  have h2pm1_ge : 2 ≤ 2 ^ (p - 1) := pow2_ge_two hpm1_ge
  have h2p_eq : 2 * 2 ^ (p - 1) = 2 ^ p := by
    cases p with
    | zero => omega
    | succ q => simp only [Nat.add_sub_cancel, Nat.pow_succ]; omega
  have h2p1_eq : 2 * 2 ^ p = 2 ^ (p + 1) := by rw [Nat.pow_succ]; omega
  -- (1) Lower endpoint `x = 2^e` (`e > e_min`)
  have h1 : qRoundEven ((1 - η) * pow2Rat p) = ((2 ^ p : Nat) : Int) ↔
      η ≤ (1 : Rat) / pow2Rat (p + 1) := by
    have hm := (qRoundEven_decay_even (2 ^ p) (by omega) (pow2_even (by omega)) η hη0).1
    have hden : (2 : Rat) * ((2 ^ p : Nat) : Rat) = pow2Rat (p + 1) := by
      unfold pow2Rat; rw [← h2p1_eq]; grind
    rw [hden] at hm
    exact hm
  -- (2) Universal normal escape iff `η ≥ 1 / (2^p + 2)`
  have h2 : (qRoundEven ((1 - η) * pow2Rat p) < ((2 ^ p : Nat) : Int) ∧
      ∀ m : Nat, 2 ^ (p - 1) < m → m ≤ 2 ^ p - 1 →
        qRoundEven ((1 - η) * (m : Rat)) < (m : Int)) ↔
      (1 : Rat) / ((2 ^ p + 2 : Nat) : Rat) ≤ η := by
    constructor
    · rintro ⟨_, hall⟩
      let m0 : Nat := 2 ^ (p - 1) + 1
      have hm0_odd : m0 % 2 = 1 := by
        have he := pow2_even hpm1_ge; omega
      have hm0_esc := hall m0 (by omega) (by omega)
      have hiff := (qRoundEven_decay_odd m0 (by omega) hm0_odd η hη0).2
      have hge := hiff.mp hm0_esc
      have hden : (2 : Rat) * (m0 : Rat) = ((2 ^ p + 2 : Nat) : Rat) := by
        have hnat : 2 * m0 = 2 ^ p + 2 := by omega
        rw [← hnat]; grind
      rwa [hden] at hge
    · intro hη
      have hden_pos : (0 : Rat) < ((2 ^ p + 2 : Nat) : Rat) :=
        rat_natCast_pos (by omega)
      constructor
      · have hlt : (1 : Rat) / pow2Rat (p + 1) < (1 : Rat) / ((2 ^ p + 2 : Nat) : Rat) := by
          apply rat_inv_lt_inv_of_lt hden_pos
          unfold pow2Rat
          exact Rat.natCast_lt_natCast.mpr (by omega)
        have hlow := (qRoundEven_decay_even (2 ^ p) (by omega) (pow2_even (by omega)) η hη0).2
        have hden : (2 : Rat) * ((2 ^ p : Nat) : Rat) = pow2Rat (p + 1) := by
          unfold pow2Rat; rw [← h2p1_eq]; grind
        rw [hden] at hlow
        exact hlow.mpr (by grind)
      · intro m hm_lo _
        by_cases hpar : m % 2 = 0
        · have hm_ge : 2 ^ (p - 1) + 2 ≤ m := by
            have he := pow2_even hpm1_ge; omega
          have hlt : (1 : Rat) / (2 * (m : Rat)) < (1 : Rat) / ((2 ^ p + 2 : Nat) : Rat) := by
            apply rat_inv_lt_inv_of_lt hden_pos
            have hnat : 2 ^ p + 2 < 2 * m := by omega
            have hnat' : ((2 ^ p + 2 : Nat) : Rat) < ((2 * m : Nat) : Rat) :=
              Rat.natCast_lt_natCast.mpr hnat
            grind
          exact (qRoundEven_decay_even m (by omega) hpar η hη0).2.mpr (by grind)
        · have hodd : m % 2 = 1 := by omega
          have hle : (1 : Rat) / (2 * (m : Rat)) ≤ (1 : Rat) / ((2 ^ p + 2 : Nat) : Rat) := by
            apply rat_inv_le_inv_of_le hden_pos
            have hnat : 2 ^ p + 2 ≤ 2 * m := by omega
            have hnat' : ((2 ^ p + 2 : Nat) : Rat) ≤ ((2 * m : Nat) : Rat) :=
              Rat.natCast_le_natCast.mpr hnat
            grind
          exact (qRoundEven_decay_odd m (by omega) hodd η hη0).2.mpr (by grind)
  -- (3) Upper endpoint `m = 2^p - 1` (odd)
  have h3 : qRoundEven ((1 - η) * ((2 ^ p - 1 : Nat) : Rat)) = ((2 ^ p - 1 : Nat) : Int) ↔
      η < (1 : Rat) / ((2 ^ (p + 1) - 2 : Nat) : Rat) := by
    have hodd : (2 ^ p - 1) % 2 = 1 := by
      have he := pow2_even (by omega : 1 ≤ p); omega
    have hm := (qRoundEven_decay_odd (2 ^ p - 1) (by omega) hodd η hη0).1
    have hden : (2 : Rat) * ((2 ^ p - 1 : Nat) : Rat) = ((2 ^ (p + 1) - 2 : Nat) : Rat) := by
      have hnat : 2 * (2 ^ p - 1) = 2 ^ (p + 1) - 2 := by omega
      rw [← hnat]; grind
    rwa [hden] at hm
  -- (4) Min-normal `x = 2^{e_min}` (`m = 2^(p-1)`)
  have h4 : qRoundEven ((1 - η) * pow2Rat (p - 1)) = ((2 ^ (p - 1) : Nat) : Int) ↔
      η ≤ (1 : Rat) / pow2Rat p := by
    have hm := (qRoundEven_decay_even (2 ^ (p - 1)) (by omega) (pow2_even hpm1_ge) η hη0).1
    have hden : (2 : Rat) * ((2 ^ (p - 1) : Nat) : Rat) = pow2Rat p := by
      unfold pow2Rat; rw [← h2p_eq]; grind
    rw [hden] at hm
    exact hm
  -- (5) R13 witness: min-normal freezes at `η = 1 / (2^p + 2)`
  have h5 : qRoundEven ((1 - (1 : Rat) / ((2 ^ p + 2 : Nat) : Rat)) * pow2Rat (p - 1)) =
      ((2 ^ (p - 1) : Nat) : Int) := by
    have hηw0 : (0 : Rat) ≤ (1 : Rat) / ((2 ^ p + 2 : Nat) : Rat) := by
      have hpos : (0 : Rat) < ((2 ^ p + 2 : Nat) : Rat) := rat_natCast_pos (by omega)
      rw [rat_le_div_iff hpos]; grind
    have hm := (qRoundEven_decay_even (2 ^ (p - 1)) (by omega) (pow2_even hpm1_ge)
      ((1 : Rat) / ((2 ^ p + 2 : Nat) : Rat)) hηw0).1
    have hden : (2 : Rat) * ((2 ^ (p - 1) : Nat) : Rat) = pow2Rat p := by
      unfold pow2Rat; rw [← h2p_eq]; grind
    rw [hden] at hm
    apply hm.mpr
    apply rat_inv_le_inv_of_le (pow2Rat_pos p)
    unfold pow2Rat
    exact Rat.natCast_le_natCast.mpr (by omega)
  -- (6) Every positive subnormal freezes when `η < 1 / (2^p - 2)`
  have h6 : η < (1 : Rat) / ((2 ^ p - 2 : Nat) : Rat) →
      ∀ m : Nat, 1 ≤ m → m ≤ 2 ^ (p - 1) - 1 →
        qRoundEven ((1 - η) * (m : Rat)) = (m : Int) := by
    intro hηsub m hm1 hm2
    have h2m_pos : (0 : Rat) < 2 * (m : Rat) := by
      have : (0 : Rat) < (m : Rat) := rat_natCast_pos (by omega)
      grind
    have hinv : (1 : Rat) / ((2 ^ p - 2 : Nat) : Rat) ≤ (1 : Rat) / (2 * (m : Rat)) := by
      apply rat_inv_le_inv_of_le h2m_pos
      have hnat : 2 * m ≤ 2 ^ p - 2 := by omega
      have hnat' : ((2 * m : Nat) : Rat) ≤ ((2 ^ p - 2 : Nat) : Rat) :=
        Rat.natCast_le_natCast.mpr hnat
      grind
    by_cases hpar : m % 2 = 0
    · exact (qRoundEven_decay_even m hm1 hpar η hη0).1.mpr (by grind)
    · exact (qRoundEven_decay_odd m hm1 (by omega) η hη0).1.mpr (by grind)
  -- (7) Largest subnormal `m = 2^(p-1) - 1` (odd) exact iff
  have h7 : qRoundEven ((1 - η) * ((2 ^ (p - 1) - 1 : Nat) : Rat)) = ((2 ^ (p - 1) - 1 : Nat) : Int) ↔
      η < (1 : Rat) / ((2 ^ p - 2 : Nat) : Rat) := by
    have hodd : (2 ^ (p - 1) - 1) % 2 = 1 := by
      have he := pow2_even hpm1_ge; omega
    have hm := (qRoundEven_decay_odd (2 ^ (p - 1) - 1) (by omega) hodd η hη0).1
    have hden : (2 : Rat) * ((2 ^ (p - 1) - 1 : Nat) : Rat) = ((2 ^ p - 2 : Nat) : Rat) := by
      have hnat : 2 * (2 ^ (p - 1) - 1) = 2 ^ p - 2 := by omega
      rw [← hnat]; grind
    rwa [hden] at hm
  exact ⟨h1, h2, h3, h4, h5, h6, h7⟩

theorem thm_u8_2_binade_bf16_fp16_instantiations :
    (1 : Rat) / ((2 ^ 8 + 2 : Nat) : Rat) = (1 : Rat) / 258 ∧
    (1 : Rat) / ((2 ^ 11 + 2 : Nat) : Rat) = (1 : Rat) / 2050 ∧
    qRoundEven ((1 - (1 : Rat) / 258) * pow2Rat 7) = 128 ∧
    qRoundEven ((1 - (1 : Rat) / 2050) * pow2Rat 10) = 1024 := by
  have hbf := (thm_u8_2_symbolic_binade_freeze_escape 8 (by decide) 0 (by decide) (by decide)).2.2.2.2.1
  have hfp := (thm_u8_2_symbolic_binade_freeze_escape 11 (by decide) 0 (by decide) (by decide)).2.2.2.2.1
  refine ⟨by grind, by grind, ?_, ?_⟩
  · simpa using hbf
  · simpa using hfp

private theorem bitvec32_msb_iff (b : BitVec 32) :
    b.msb = true ↔ 2 ^ 31 ≤ b.toNat := by
  rw [BitVec.msb_eq_decide]
  simp only [decide_eq_true_eq]

private theorem float32ToOrderedUInt_toNat_neg (b : BitVec 32) (h : b.msb = true) :
    (float32ToOrderedUInt b).toNat = 2 ^ 31 - 1 - f32Mag b := by
  unfold float32ToOrderedUInt f32Mag
  simp only [h, ↓reduceIte, BitVec.toNat_not]
  have hge : 2 ^ 31 ≤ b.toNat := (bitvec32_msb_iff b).mp h
  have hlt : b.toNat < 2 ^ 32 := b.isLt
  omega

private theorem float32ToOrderedUInt_toNat_pos (b : BitVec 32) (h : b.msb = false) :
    (float32ToOrderedUInt b).toNat = 2 ^ 31 + f32Mag b := by
  unfold float32ToOrderedUInt f32Mag
  simp only [h, Bool.false_eq_true, ↓reduceIte, BitVec.toNat_xor]
  have hlt : b.toNat < 2 ^ 31 := by
    by_cases hlt' : b.toNat < 2 ^ 31
    · exact hlt'
    · have hm : b.msb = true := (bitvec32_msb_iff b).mpr (by omega)
      rw [h] at hm; exact absurd hm Bool.false_ne_true
  have h8 : (0x80000000#32).toNat = 2 ^ 31 := by decide
  rw [h8]
  have hxor : b.toNat ^^^ 2 ^ 31 = 2 ^ 31 + b.toNat := by
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_xor, Nat.testBit_two_pow]
    by_cases hi : i < 31
    · have hne : decide (31 = i) = false := by simp; omega
      rw [hne, Bool.xor_false]
      have hadd : (2 ^ 31 + b.toNat).testBit i = b.toNat.testBit i := by
        rw [Nat.testBit, Nat.shiftRight_eq_div_pow]
        have hdiv : 2 ^ 31 = 2 ^ i * 2 ^ (31 - i) := by
          rw [← Nat.pow_add]; congr 1; omega
        rw [hdiv, Nat.mul_add_div (Nat.two_pow_pos i)]
        have heven : (2 ^ (31 - i)) % 2 = 0 := pow2_even (by omega)
        have hmod : (2 ^ (31 - i) + b.toNat / 2 ^ i) % 2 = (b.toNat / 2 ^ i) % 2 := by omega
        have hand1 : ∀ x : Nat, (1 &&& x) = x % 2 := by
          intro x; rw [Nat.and_comm, Nat.and_one_is_mod]
        rw [hand1, hmod, ← hand1]
        rw [Nat.testBit, Nat.shiftRight_eq_div_pow]
      exact hadd.symm
    · have hzero : b.toNat.testBit i = false := by
        apply Nat.testBit_lt_two_pow
        have hle : 2 ^ 31 ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) (by omega)
        omega
      rw [hzero, Bool.false_xor]
      by_cases h31 : i = 31
      · subst h31
        simp only [decide_true]
        rw [Nat.testBit, Nat.shiftRight_eq_div_pow]
        have hdiv : (2 ^ 31 + b.toNat) / 2 ^ 31 = 1 := by
          rw [Nat.add_comm, Nat.add_div_right _ (Nat.two_pow_pos 31), Nat.div_eq_of_lt hlt]
        rw [hdiv]; rfl
      · have hne : decide (31 = i) = false := by simp; omega
        rw [hne]
        have hlt2 : 2 ^ 31 + b.toNat < 2 ^ i := by
          have h32 : 2 ^ 32 ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) (by omega)
          omega
        exact (Nat.testBit_lt_two_pow hlt2).symm
  rw [hxor]
  omega

theorem thm_u8_2_hist11_bitvec32_order_iso :
    (∀ b : BitVec 32, orderedUIntToFloat32 (float32ToOrderedUInt b) = b) ∧
    (∀ u : BitVec 32, float32ToOrderedUInt (orderedUIntToFloat32 u) = u) ∧
    (∀ a b : BitVec 32, ¬ f32IsNaN a → ¬ f32IsNaN b →
      (f32TotalLt a b ↔ (float32ToOrderedUInt a).toNat < (float32ToOrderedUInt b).toNat)) ∧
    (¬ f32IsNaN 0x80000000#32 ∧ ¬ f32IsNaN 0x00000000#32 ∧
      float32ToOrderedUInt 0x80000000#32 = 0x7FFFFFFF#32 ∧
      float32ToOrderedUInt 0x00000000#32 = 0x80000000#32 ∧
      (0x7FFFFFFF#32).toNat < (0x80000000#32).toNat ∧
      f32TotalLt 0x80000000#32 0x00000000#32) ∧
    (∀ a b : BitVec 32, ¬ f32IsNaN a → ¬ f32IsNaN b →
      f32TotalLt a b → hist11Bucket a ≤ hist11Bucket b) ∧
    (∀ a b : BitVec 32, ¬ f32IsNaN a → ¬ f32IsNaN b →
      hist11Bucket a < hist11Bucket b → f32TotalLt a b) := by
  have hiso : ∀ a b : BitVec 32, ¬ f32IsNaN a → ¬ f32IsNaN b →
      (f32TotalLt a b ↔ (float32ToOrderedUInt a).toNat < (float32ToOrderedUInt b).toNat) := by
    intro a b _ _
    unfold f32TotalLt
    have hma : f32Mag a < 2 ^ 31 := Nat.mod_lt _ (by decide)
    have hmb : f32Mag b < 2 ^ 31 := Nat.mod_lt _ (by decide)
    cases ha : a.msb <;> cases hb : b.msb
    · rw [float32ToOrderedUInt_toNat_pos a ha, float32ToOrderedUInt_toNat_pos b hb]
      simp
    · rw [float32ToOrderedUInt_toNat_pos a ha, float32ToOrderedUInt_toNat_neg b hb]
      simp; omega
    · rw [float32ToOrderedUInt_toNat_neg a ha, float32ToOrderedUInt_toNat_pos b hb]
      simp; omega
    · rw [float32ToOrderedUInt_toNat_neg a ha, float32ToOrderedUInt_toNat_neg b hb]
      simp; omega
  refine ⟨float32ToOrderedUInt_inv, orderedUIntToFloat32_inv, hiso, ?_, ?_, ?_⟩
  · refine ⟨?_, ?_, by decide, by decide, by decide, ?_⟩
    · unfold f32IsNaN f32Exp f32Mant; decide
    · unfold f32IsNaN f32Exp f32Mant; decide
    · unfold f32TotalLt; left; decide
  · intro a b ha hb hlt
    have hu := (hiso a b ha hb).mp hlt
    unfold hist11Bucket
    exact Nat.div_le_div_right (Nat.le_of_lt hu)
  · intro a b ha hb hlt
    apply (hiso a b ha hb).mpr
    unfold hist11Bucket at hlt
    omega

private theorem f16_mkF16_fields (s : Bool) (e m : Nat) (he : e < 32) (hm : m < 1024) :
    f16Sign (mkF16 s e m) = s ∧ f16Exp (mkF16 s e m) = e ∧ f16Mant (mkF16 s e m) = m := by
  have hval : (mkF16 s e m).toNat = (if s then 32768 else 0) + e * 1024 + m := by
    unfold mkF16
    simp only [BitVec.toNat_ofNat]
    have h1 : e % 32 = e := Nat.mod_eq_of_lt he
    have h2 : m % 1024 = m := Nat.mod_eq_of_lt hm
    rw [h1, h2]
    cases s <;> (simp only [↓reduceIte, Bool.false_eq_true]; exact Nat.mod_eq_of_lt (by omega))
  refine ⟨?_, ?_, ?_⟩
  · unfold f16Sign
    rw [BitVec.msb_eq_decide, hval]
    cases s <;> (simp; omega)
  · unfold f16Exp; rw [hval]; cases s <;> (simp; omega)
  · unfold f16Mant; rw [hval]; cases s <;> (simp; omega)

private theorem f16AbsVal_shift_pow2 (b : BitVec 16) (k : Nat)
    (he1 : 1 ≤ f16Exp b) (he30 : f16Exp b ≤ 30) (hk : k < f16Exp b) :
    f16AbsVal (f16ShiftPow2Neg b k) = f16AbsVal b / pow2Rat k := by
  have hfields := f16_mkF16_fields (f16Sign b) (f16Exp b - k) (f16Mant b) (by omega) (Nat.mod_lt _ (by decide))
  unfold f16ShiftPow2Neg
  unfold f16AbsVal
  rw [hfields.2.1, hfields.2.2]
  have he_ne : f16Exp b ≠ 0 := by omega
  have hek_ne : f16Exp b - k ≠ 0 := by omega
  simp only [he_ne, hek_ne, ↓reduceIte]
  let M : Rat := ((1024 + f16Mant b : Nat) : Rat)
  change (if f16Exp b - k ≤ 25 then M / pow2Rat (25 - (f16Exp b - k))
          else M * pow2Rat (f16Exp b - k - 25)) =
         (if f16Exp b ≤ 25 then M / pow2Rat (25 - f16Exp b)
          else M * pow2Rat (f16Exp b - 25)) / pow2Rat k
  by_cases h1 : f16Exp b ≤ 25
  · have h2 : f16Exp b - k ≤ 25 := by omega
    simp only [h1, h2, ↓reduceIte]
    have hexp : 25 - (f16Exp b - k) = (25 - f16Exp b) + k := by omega
    rw [hexp, pow2Rat_add]
    have ha := pow2Rat_ne_zero (25 - f16Exp b)
    have hb := pow2Rat_ne_zero k
    rw [Rat.div_def, Rat.div_def, Rat.div_def, rat_mul_inv _ _ ha hb]
    grind
  · by_cases h2 : f16Exp b - k ≤ 25
    · simp only [h1, h2, ↓reduceIte]
      have hexp : k = (25 - (f16Exp b - k)) + (f16Exp b - 25) := by omega
      rw [hexp, pow2Rat_add]
      have ha := pow2Rat_ne_zero (25 - (f16Exp b - k))
      have hb := pow2Rat_ne_zero (f16Exp b - 25)
      rw [Rat.div_def, Rat.div_def, rat_mul_inv _ _ ha hb]
      have hcancel : pow2Rat (f16Exp b - 25) * (pow2Rat (f16Exp b - 25))⁻¹ = 1 :=
        Rat.mul_inv_cancel _ hb
      grind
    · simp only [h1, h2, ↓reduceIte]
      have hexp : f16Exp b - 25 = (f16Exp b - k - 25) + k := by omega
      rw [hexp, pow2Rat_add]
      have hb := pow2Rat_ne_zero k
      rw [Rat.div_def]
      calc M * pow2Rat (f16Exp b - k - 25)
          = M * pow2Rat (f16Exp b - k - 25) * 1 := by grind
        _ = M * pow2Rat (f16Exp b - k - 25) * (pow2Rat k * (pow2Rat k)⁻¹) := by
              rw [Rat.mul_inv_cancel _ hb]
        _ = M * (pow2Rat (f16Exp b - k - 25) * pow2Rat k) * (pow2Rat k)⁻¹ := by grind

theorem thm_u8_2_maxabs_rmsnorm_pow2_shift_and_fp16_2048 :
    (∀ {D : Nat} (x : Fin D → Rat) (M : Rat),
      0 < M → (∀ i : Fin D, rabs (x i) ≤ M) → (∃ j : Fin D, rabs (x j) = M) →
      let u : Fin D → Rat := fun i => x i / M
      (∀ i : Fin D, rabs (u i) ≤ 1) ∧ 1 ≤ normSq u ∧ normSq u ≤ (D : Rat)) ∧
    (∀ (b : BitVec 16) (k : Nat),
      1 ≤ f16Exp b → f16Exp b ≤ 30 → k < f16Exp b →
      f16Sign (f16ShiftPow2Neg b k) = f16Sign b ∧
      f16Mant (f16ShiftPow2Neg b k) = f16Mant b ∧
      f16Exp (f16ShiftPow2Neg b k) = f16Exp b - k ∧
      f16Val (f16ShiftPow2Neg b k) = f16Val b / pow2Rat k) ∧
    (∀ δ : Rat, 0 ≤ δ → δ ≤ 1 → rtnGrid 2 (2048 + δ) = 2048) := by
  refine ⟨?_, ?_, ?_⟩
  · intro D x M hM hle ⟨j, hj⟩
    dsimp only
    have hM_ne : M ≠ 0 := by grind
    have hrabs_u : ∀ i : Fin D, rabs (x i / M) = rabs (x i) / M := by
      intro i
      rw [Rat.div_def, rabs_mul]
      have hinv : rabs M⁻¹ = M⁻¹ := by
        unfold rabs
        have hpos : 0 ≤ M⁻¹ := by
          have : 0 ≤ (1 : Rat) / M := (rat_le_div_iff hM).mpr (by grind)
          simpa [Rat.div_def] using this
        simp [hpos]
      rw [hinv, ← Rat.div_def]
    have hu_le : ∀ i : Fin D, rabs (x i / M) ≤ 1 := by
      intro i
      rw [hrabs_u i, rat_div_le_iff hM]
      have := hle i
      grind
    have huj : (x j / M) * (x j / M) = 1 := by
      rw [← rabs_sq, hrabs_u j, hj, Rat.div_def, Rat.mul_inv_cancel M hM_ne]
      grind
    refine ⟨hu_le, ?_, ?_⟩
    · have hge := sumFin_le_of_nonneg (fun i : Fin D => (x i / M) * (x i / M)) j (fun i => sq_nonneg _)
      unfold normSq dot
      rw [huj] at hge
      exact hge
    · unfold normSq dot
      have hsum : sumFin (fun i : Fin D => (x i / M) * (x i / M)) ≤ sumFin (fun _ : Fin D => (1 : Rat)) := by
        apply sumFin_le_sumFin
        intro i
        rw [← rabs_sq]
        have h1 := hu_le i
        have h0 := rabs_nonneg (x i / M)
        have hmul := Rat.mul_nonneg (by grind : 0 ≤ 1 - rabs (x i / M)) (by grind : 0 ≤ 1 + rabs (x i / M))
        grind
      rw [sumFin_const] at hsum
      grind
  · intro b k he1 he30 hk
    have hfields := f16_mkF16_fields (f16Sign b) (f16Exp b - k) (f16Mant b) (by omega) (Nat.mod_lt _ (by decide))
    have habs := f16AbsVal_shift_pow2 b k he1 he30 hk
    refine ⟨hfields.1, hfields.2.2, hfields.2.1, ?_⟩
    unfold f16Val f16ShiftPow2Neg
    rw [hfields.1]
    change (if f16Sign b then -f16AbsVal (f16ShiftPow2Neg b k) else f16AbsVal (f16ShiftPow2Neg b k)) =
      (if f16Sign b then -f16AbsVal b else f16AbsVal b) / pow2Rat k
    rw [habs]
    cases f16Sign b
    · simp
    · simp; rw [Rat.div_def, Rat.div_def]; grind
  · intro δ hδ0 hδ1
    unfold rtnGrid
    have hdiv : (2048 + δ) / 2 = 1024 + δ / 2 := by
      rw [Rat.div_def, Rat.div_def]; grind
    rw [hdiv]
    by_cases h1 : δ = 1
    · rw [h1]
      have hq := qRoundEven_int_add_half 1024
      have heq : ((1024 : Int) : Rat) + (1 : Rat) / 2 = 1024 + (1 : Rat) / 2 := by grind
      rw [← heq, hq]
      have hmod : (1024 : Int) % 2 = 0 := by decide
      simp only [hmod, ↓reduceIte]
      grind
    · unfold qRoundEven
      dsimp only
      have hlt : δ / 2 < (1 : Rat) / 2 := by grind
      have hfl : (1024 + δ / 2).floor = 1024 :=
        rat_floor_eq_of_bounds (k := 1024) (by grind) (by grind)
      rw [hfl]
      have hfrac : 1024 + δ / 2 - ((1024 : Int) : Rat) < (1 : Rat) / 2 := by grind
      simp only [hfrac, ↓reduceIte]
      grind

/-! #### SWAR & Sharp 3-Op vs. 2-Op `FP4 E2M1` Helpers -/

private theorem packLanes_add : ∀ {P : Nat} (w : Nat) (f g : Fin P → Nat),
    packLanes w (fun i => f i + g i) = packLanes w f + packLanes w g
  | 0, _, _, _ => rfl
  | _ + 1, w, f, g => by
      simp only [packLanes, packLanes_add w (fun i => f i.succ) (fun i => g i.succ)]
      rw [Nat.mul_add]
      omega

private theorem packLanes_extract : ∀ {P : Nat} (w : Nat) (f : Fin P → Nat),
    (∀ i : Fin P, f i < 2 ^ w) → ∀ i : Fin P, extractLane w i.val (packLanes w f) = f i
  | 0, _, _, _, i => Fin.elim0 i
  | m + 1, w, f, hlt, i => by
      have hpos : 0 < 2 ^ w := Nat.two_pow_pos w
      cases i using Fin.cases with
      | zero =>
          unfold extractLane
          simp only [Fin.val_zero, Nat.mul_zero, Nat.pow_zero, Nat.div_one, packLanes]
          rw [Nat.mul_comm (2 ^ w), Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (hlt 0)]
      | succ k =>
          have ih := packLanes_extract w (fun j => f j.succ) (fun j => hlt j.succ) k
          unfold extractLane at ih ⊢
          simp only [Fin.val_succ, packLanes]
          have hexp : 2 ^ (w * (k.val + 1)) = 2 ^ w * 2 ^ (w * k.val) := by
            rw [Nat.mul_add, Nat.mul_one, Nat.add_comm, Nat.pow_add]
          rw [hexp, ← Nat.div_div_eq_div_mul]
          have hdiv : (f 0 + 2 ^ w * packLanes w (fun j => f j.succ)) / 2 ^ w =
              packLanes w (fun j => f j.succ) := by
            rw [Nat.add_mul_div_left _ _ hpos, Nat.div_eq_of_lt (hlt 0), Nat.zero_add]
          rw [hdiv]
          exact ih

private theorem extractLane_lt (w i x : Nat) : extractLane w i x < 2 ^ w :=
  Nat.mod_lt _ (Nat.two_pow_pos w)

private theorem packLanes_lt_pow : ∀ {P : Nat} (w : Nat) (f : Fin P → Nat),
    (∀ i : Fin P, f i < 2 ^ w) → packLanes w f < 2 ^ (P * w)
  | 0, w, _, _ => by
      simp only [packLanes, Nat.zero_mul, Nat.pow_zero]
      omega
  | m + 1, w, f, hlt => by
      have ih := packLanes_lt_pow w (fun i => f i.succ) (fun i => hlt i.succ)
      have h0 : f 0 < 2 ^ w := hlt 0
      have hpow : 2 ^ ((m + 1) * w) = 2 ^ w * 2 ^ (m * w) := by
        rw [Nat.add_mul, Nat.one_mul, Nat.add_comm, Nat.pow_add]
      simp only [packLanes]
      have hmul : 2 ^ w * (packLanes w (fun i => f i.succ) + 1) ≤ 2 ^ w * 2 ^ (m * w) :=
        Nat.mul_le_mul_left (2 ^ w) ih
      rw [Nat.mul_add, Nat.mul_one] at hmul
      omega

private theorem mod_sub_eq_of_add_lt (M a b diff : Nat) (hM : 0 < M)
    (heq : a = b + diff) (hdiff : diff < M) :
    (a % M + M - b % M) % M = diff := by
  have ha : a % M = (b % M + diff) % M := by
    rw [heq, Nat.add_mod, Nat.mod_eq_of_lt hdiff]
  have hb_lt : b % M < M := Nat.mod_lt b hM
  rw [ha]
  by_cases hlt : b % M + diff < M
  · rw [Nat.mod_eq_of_lt hlt]
    have hsub : b % M + diff + M - b % M = diff + M := by omega
    rw [hsub, Nat.add_mod_right, Nat.mod_eq_of_lt hdiff]
  · have hwrap : (b % M + diff) % M = b % M + diff - M := by
      have hrewrite : b % M + diff = (b % M + diff - M) + M := by omega
      conv => lhs; rw [hrewrite]
      rw [Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    rw [hwrap]
    have hsub : b % M + diff - M + M - b % M = diff := by omega
    rw [hsub, Nat.mod_eq_of_lt hdiff]

private theorem no_1op_fp4_mk (op : IsaOp) (k : Nat) :
    ∃ m : Fin 8, evalIsaOp op m.val k ≠ fp4E2M1Twice m := by
  cases op
  · by_cases h : k % 4294967296 = 0
    · exact ⟨⟨7, by decide⟩, by simp only [evalIsaOp, fp4E2M1Twice]; omega⟩
    · exact ⟨⟨0, by decide⟩, by simp only [evalIsaOp, fp4E2M1Twice]; omega⟩
  · by_cases h : k % 4294967296 = 0
    · exact ⟨⟨7, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice, h]
        have h7 : 7 % 4294967296 = 7 := Nat.mod_eq_of_lt (by omega)
        rw [h7]; omega⟩
    · exact ⟨⟨0, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice]
        have h0 : 0 % 4294967296 = 0 := Nat.zero_mod _
        rw [h0]; omega⟩
  · by_cases h : k % 32 = 0
    · exact ⟨⟨7, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice, h]
        have h7 : 7 % 4294967296 = 7 := Nat.mod_eq_of_lt (by omega)
        rw [h7, Nat.shiftLeft_zero, h7]; omega⟩
    · exact ⟨⟨1, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice]
        have hk : 1 ≤ k % 32 ∧ k % 32 < 32 := ⟨by omega, Nat.mod_lt _ (by decide)⟩
        have h1 : 1 % 4294967296 = 1 := Nat.mod_eq_of_lt (by omega)
        rw [h1]
        have hsh : 1 <<< (k % 32) = 2 ^ (k % 32) := by rw [Nat.shiftLeft_eq]; omega
        rw [hsh]
        have hge : 2 ≤ 2 ^ (k % 32) := pow2_ge_two hk.1
        have hlt : 2 ^ (k % 32) < 4294967296 := by
          have h31 : 2 ^ (k % 32) ≤ 2 ^ 31 := Nat.pow_le_pow_right (by omega : 0 < 2) (by omega)
          omega
        rw [Nat.mod_eq_of_lt hlt]; omega⟩
  · exact ⟨⟨7, by decide⟩, by
      simp only [evalIsaOp, fp4E2M1Twice]
      have h7 : 7 % 4294967296 = 7 := Nat.mod_eq_of_lt (by omega)
      rw [h7]
      have hle : 7 >>> (k % 32) ≤ 7 := by
        rw [Nat.shiftRight_eq_div_pow]; exact Nat.div_le_self _ _
      omega⟩
  · exact ⟨⟨7, by decide⟩, by
      simp only [evalIsaOp, fp4E2M1Twice]
      have h7 : 7 % 4294967296 = 7 := Nat.mod_eq_of_lt (by omega)
      rw [h7]
      have hle : 7 &&& (k % 4294967296) ≤ 7 := Nat.and_le_left
      omega⟩
  · by_cases h : k % 4294967296 = 0
    · exact ⟨⟨7, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice, h]
        have h7 : 7 % 4294967296 = 7 := Nat.mod_eq_of_lt (by omega)
        rw [h7, Nat.or_zero]; omega⟩
    · exact ⟨⟨0, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice]
        have h0 : 0 % 4294967296 = 0 := Nat.zero_mod _
        rw [h0, Nat.zero_or]; exact h⟩
  · by_cases h : k % 4294967296 = 0
    · exact ⟨⟨7, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice, h]
        have h7 : 7 % 4294967296 = 7 := Nat.mod_eq_of_lt (by omega)
        rw [h7, Nat.xor_zero]; omega⟩
    · exact ⟨⟨0, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice]
        have h0 : 0 % 4294967296 = 0 := Nat.zero_mod _
        rw [h0, Nat.zero_xor]; exact h⟩

private theorem no_1op_fp4_km (op : IsaOp) (k : Nat) :
    ∃ m : Fin 8, evalIsaOp op k m.val ≠ fp4E2M1Twice m := by
  cases op
  · by_cases h : k % 4294967296 = 0
    · exact ⟨⟨7, by decide⟩, by simp only [evalIsaOp, fp4E2M1Twice]; omega⟩
    · exact ⟨⟨0, by decide⟩, by simp only [evalIsaOp, fp4E2M1Twice]; omega⟩
  · by_cases h : k % 4294967296 = 0
    · exact ⟨⟨1, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice, h]
        have h1 : 1 % 4294967296 = 1 := Nat.mod_eq_of_lt (by omega)
        rw [h1]; omega⟩
    · exact ⟨⟨0, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice]
        have h0 : 0 % 4294967296 = 0 := Nat.zero_mod _
        rw [h0]; omega⟩
  · by_cases h : k % 4294967296 = 0
    · exact ⟨⟨1, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice, h]
        have hsh : 0 <<< (1 % 32) = 0 := by decide
        rw [hsh, Nat.zero_mod]; omega⟩
    · exact ⟨⟨0, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice]
        have h0 : (0 % 32) = 0 := rfl
        rw [h0, Nat.shiftLeft_zero, Nat.mod_mod]; exact h⟩
  · by_cases h : k % 4294967296 = 0
    · exact ⟨⟨1, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice, h]
        have hsh : 0 >>> (1 % 32) = 0 := by decide
        rw [hsh]; omega⟩
    · exact ⟨⟨0, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice]
        have h0 : (0 % 32) = 0 := rfl
        rw [h0, Nat.shiftRight_zero]; exact h⟩
  · exact ⟨⟨7, by decide⟩, by
      simp only [evalIsaOp, fp4E2M1Twice]
      have h7 : 7 % 4294967296 = 7 := Nat.mod_eq_of_lt (by omega)
      rw [h7]
      have hle : (k % 4294967296) &&& 7 ≤ 7 := Nat.and_le_right
      omega⟩
  · by_cases h : k % 4294967296 = 0
    · exact ⟨⟨7, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice, h]
        have h7 : 7 % 4294967296 = 7 := Nat.mod_eq_of_lt (by omega)
        rw [h7, Nat.zero_or]; omega⟩
    · exact ⟨⟨0, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice]
        have h0 : 0 % 4294967296 = 0 := Nat.zero_mod _
        rw [h0, Nat.or_zero]; exact h⟩
  · by_cases h : k % 4294967296 = 0
    · exact ⟨⟨7, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice, h]
        have h7 : 7 % 4294967296 = 7 := Nat.mod_eq_of_lt (by omega)
        rw [h7, Nat.zero_xor]; omega⟩
    · exact ⟨⟨0, by decide⟩, by
        simp only [evalIsaOp, fp4E2M1Twice]
        have h0 : 0 % 4294967296 = 0 := Nat.zero_mod _
        rw [h0, Nat.xor_zero]; exact h⟩

private theorem no_1op_fp4_mm (op : IsaOp) :
    ∃ m : Fin 8, evalIsaOp op m.val m.val ≠ fp4E2M1Twice m := by
  cases op
  · exact ⟨⟨7, by decide⟩, by simp only [evalIsaOp, fp4E2M1Twice]; omega⟩
  · exact ⟨⟨7, by decide⟩, by
      simp only [evalIsaOp, fp4E2M1Twice]
      have h7 : 7 % 4294967296 = 7 := Nat.mod_eq_of_lt (by omega)
      rw [h7]; omega⟩
  · exact ⟨⟨7, by decide⟩, by
      simp only [evalIsaOp, fp4E2M1Twice]
      have h7 : 7 % 4294967296 = 7 := Nat.mod_eq_of_lt (by omega)
      have hsh : 7 <<< 7 = 896 := by decide
      rw [h7, hsh]; omega⟩
  · exact ⟨⟨7, by decide⟩, by
      simp only [evalIsaOp, fp4E2M1Twice]
      have h7 : 7 % 4294967296 = 7 := Nat.mod_eq_of_lt (by omega)
      have hsh : 7 >>> 7 = 0 := by decide
      rw [h7, hsh]; omega⟩
  · exact ⟨⟨7, by decide⟩, by
      simp only [evalIsaOp, fp4E2M1Twice]
      have h7 : 7 % 4294967296 = 7 := Nat.mod_eq_of_lt (by omega)
      rw [h7]; decide⟩
  · exact ⟨⟨7, by decide⟩, by
      simp only [evalIsaOp, fp4E2M1Twice]
      have h7 : 7 % 4294967296 = 7 := Nat.mod_eq_of_lt (by omega)
      rw [h7]; decide⟩
  · exact ⟨⟨7, by decide⟩, by
      simp only [evalIsaOp, fp4E2M1Twice]
      have h7 : 7 % 4294967296 = 7 := Nat.mod_eq_of_lt (by omega)
      rw [h7]; decide⟩

private theorem no_1op_fp4 (op : IsaOp) (k : Nat) :
    (∃ m : Fin 8, evalIsaOp op m.val k ≠ fp4E2M1Twice m) ∧
    (∃ m : Fin 8, evalIsaOp op k m.val ≠ fp4E2M1Twice m) ∧
    (∃ m : Fin 8, evalIsaOp op m.val m.val ≠ fp4E2M1Twice m) :=
  ⟨no_1op_fp4_mk op k, no_1op_fp4_km op k, no_1op_fp4_mm op⟩

private def checkOp2WithR1 (r0 r1 r5 r7 : Nat) (op2 : IsaOp) (a2 b2 : Operand2Imm4) : Bool :=
  let v7 := evalIsaOp op2 (evalOperand2Imm4 7 r7 a2) (evalOperand2Imm4 7 r7 b2)
  if v7 != 12 then true
  else
    let v0 := evalIsaOp op2 (evalOperand2Imm4 0 r0 a2) (evalOperand2Imm4 0 r0 b2)
    if v0 != 0 then true
    else
      let v1 := evalIsaOp op2 (evalOperand2Imm4 1 r1 a2) (evalOperand2Imm4 1 r1 b2)
      if v1 != 1 then true
      else
        let v5 := evalIsaOp op2 (evalOperand2Imm4 5 r5 a2) (evalOperand2Imm4 5 r5 b2)
        v5 != 6

private def allIsaOps : List IsaOp := [.add, .sub, .shl, .shr, .band, .bor, .bxor]

private def allImms16 : List (Fin 16) :=
  [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩,
   ⟨4, by decide⟩, ⟨5, by decide⟩, ⟨6, by decide⟩, ⟨7, by decide⟩,
   ⟨8, by decide⟩, ⟨9, by decide⟩, ⟨10, by decide⟩, ⟨11, by decide⟩,
   ⟨12, by decide⟩, ⟨13, by decide⟩, ⟨14, by decide⟩, ⟨15, by decide⟩]

private def allOp2PairsReg1 : List (Operand2Imm4 × Operand2Imm4) :=
  (.reg1, .reg1) :: (.reg1, .inp) :: (.inp, .reg1) ::
    ((allImms16.map (fun c => (.reg1, .imm c))) ++ (allImms16.map (fun c => (.imm c, .reg1))))

private def allOp1PairsNonConst : List (Operand1Imm4 × Operand1Imm4) :=
  (.inp, .inp) ::
    ((allImms16.map (fun c => (.inp, .imm c))) ++ (allImms16.map (fun c => (.imm c, .inp))))

private def checkForOp1 (op1 : IsaOp) : Bool :=
  allOp1PairsNonConst.all fun (a1, b1) =>
    let r0 := evalIsaOp op1 (evalOperand1Imm4 0 a1) (evalOperand1Imm4 0 b1)
    let r1 := evalIsaOp op1 (evalOperand1Imm4 1 a1) (evalOperand1Imm4 1 b1)
    let r5 := evalIsaOp op1 (evalOperand1Imm4 5 a1) (evalOperand1Imm4 5 b1)
    let r7 := evalIsaOp op1 (evalOperand1Imm4 7 a1) (evalOperand1Imm4 7 b1)
    allIsaOps.all fun op2 =>
      allOp2PairsReg1.all fun (a2, b2) =>
        checkOp2WithR1 r0 r1 r5 r7 op2 a2 b2

private theorem checkForOp1_add  : checkForOp1 .add  = true := by decide +kernel
private theorem checkForOp1_sub  : checkForOp1 .sub  = true := by decide +kernel
private theorem checkForOp1_shl  : checkForOp1 .shl  = true := by decide +kernel
private theorem checkForOp1_shr  : checkForOp1 .shr  = true := by decide +kernel
private theorem checkForOp1_band : checkForOp1 .band = true := by decide +kernel
private theorem checkForOp1_bor  : checkForOp1 .bor  = true := by decide +kernel
private theorem checkForOp1_bxor : checkForOp1 .bxor = true := by decide +kernel

private theorem mem_allIsaOps (op : IsaOp) : op ∈ allIsaOps := by
  cases op <;> decide

private theorem mem_allImms16 (c : Fin 16) : c ∈ allImms16 := by
  have h : ∀ i : Fin 16, i ∈ allImms16 := by decide
  exact h c

private theorem checkOp2WithR1_sound (c : Circuit2OpImm4)
    (h : checkOp2WithR1
      (evalIsaOp c.op1 (evalOperand1Imm4 0 c.a1) (evalOperand1Imm4 0 c.b1))
      (evalIsaOp c.op1 (evalOperand1Imm4 1 c.a1) (evalOperand1Imm4 1 c.b1))
      (evalIsaOp c.op1 (evalOperand1Imm4 5 c.a1) (evalOperand1Imm4 5 c.b1))
      (evalIsaOp c.op1 (evalOperand1Imm4 7 c.a1) (evalOperand1Imm4 7 c.b1))
      c.op2 c.a2 c.b2 = true) :
    ∃ m : Fin 8, evalCircuit2OpImm4 c m ≠ fp4E2M1Twice m := by
  unfold checkOp2WithR1 at h
  dsimp only at h
  by_cases h7 : evalCircuit2OpImm4 c ⟨7, by decide⟩ = 12
  · have h7b : (evalIsaOp c.op2 (evalOperand2Imm4 7 (evalIsaOp c.op1 (evalOperand1Imm4 7 c.a1) (evalOperand1Imm4 7 c.b1)) c.a2)
      (evalOperand2Imm4 7 (evalIsaOp c.op1 (evalOperand1Imm4 7 c.a1) (evalOperand1Imm4 7 c.b1)) c.b2) != 12) = false := by
      simpa [evalCircuit2OpImm4] using h7
    rw [h7b] at h
    simp only [Bool.false_eq_true, ↓reduceIte] at h
    by_cases h0 : evalCircuit2OpImm4 c ⟨0, by decide⟩ = 0
    · have h0b : (evalIsaOp c.op2 (evalOperand2Imm4 0 (evalIsaOp c.op1 (evalOperand1Imm4 0 c.a1) (evalOperand1Imm4 0 c.b1)) c.a2)
        (evalOperand2Imm4 0 (evalIsaOp c.op1 (evalOperand1Imm4 0 c.a1) (evalOperand1Imm4 0 c.b1)) c.b2) != 0) = false := by
        simpa [evalCircuit2OpImm4] using h0
      rw [h0b] at h
      simp only [Bool.false_eq_true, ↓reduceIte] at h
      by_cases h1 : evalCircuit2OpImm4 c ⟨1, by decide⟩ = 1
      · have h1b : (evalIsaOp c.op2 (evalOperand2Imm4 1 (evalIsaOp c.op1 (evalOperand1Imm4 1 c.a1) (evalOperand1Imm4 1 c.b1)) c.a2)
          (evalOperand2Imm4 1 (evalIsaOp c.op1 (evalOperand1Imm4 1 c.a1) (evalOperand1Imm4 1 c.b1)) c.b2) != 1) = false := by
          simpa [evalCircuit2OpImm4] using h1
        rw [h1b] at h
        simp only [Bool.false_eq_true, ↓reduceIte] at h
        refine ⟨⟨5, by decide⟩, ?_⟩
        intro h5
        have h5b : (evalIsaOp c.op2 (evalOperand2Imm4 5 (evalIsaOp c.op1 (evalOperand1Imm4 5 c.a1) (evalOperand1Imm4 5 c.b1)) c.a2)
          (evalOperand2Imm4 5 (evalIsaOp c.op1 (evalOperand1Imm4 5 c.a1) (evalOperand1Imm4 5 c.b1)) c.b2) != 6) = false := by
          simpa [evalCircuit2OpImm4, fp4E2M1Twice] using h5
        rw [h5b] at h
        exact Bool.false_ne_true h
      · exact ⟨⟨1, by decide⟩, by simpa [fp4E2M1Twice] using h1⟩
    · exact ⟨⟨0, by decide⟩, by simpa [fp4E2M1Twice] using h0⟩
  · exact ⟨⟨7, by decide⟩, by simpa [fp4E2M1Twice] using h7⟩

private theorem no_2op_fp4_circuit (c : Circuit2OpImm4) :
    ∃ m : Fin 8, evalCircuit2OpImm4 c m ≠ fp4E2M1Twice m := by
  have hconst_kill : ∀ k : Nat, ∃ m : Fin 8, k ≠ fp4E2M1Twice m := by
    intro k
    by_cases h0 : k = 0
    · exact ⟨⟨1, by decide⟩, by simp [fp4E2M1Twice, h0]⟩
    · exact ⟨⟨0, by decide⟩, by simp [fp4E2M1Twice, h0]⟩
  -- Case split on whether `op1` is constant-only or `op2` ignores `reg1`
  cases ha1 : c.a1 <;> cases hb1 : c.b1
  case imm.imm c1 c2 =>
    let k1 := evalIsaOp c.op1 c1.val c2.val
    cases ha2 : c.a2 <;> cases hb2 : c.b2
    · simpa [evalCircuit2OpImm4, ha1, hb1, ha2, hb2, evalOperand1Imm4, evalOperand2Imm4] using (no_1op_fp4 c.op2 0).2.2
    · simpa [evalCircuit2OpImm4, ha1, hb1, ha2, hb2, evalOperand1Imm4, evalOperand2Imm4] using (no_1op_fp4 c.op2 k1).1
    · rename_i d2
      simpa [evalCircuit2OpImm4, ha1, hb1, ha2, hb2, evalOperand1Imm4, evalOperand2Imm4] using (no_1op_fp4 c.op2 d2.val).1
    · simpa [evalCircuit2OpImm4, ha1, hb1, ha2, hb2, evalOperand1Imm4, evalOperand2Imm4] using (no_1op_fp4 c.op2 k1).2.1
    · simpa [evalCircuit2OpImm4, ha1, hb1, ha2, hb2, evalOperand1Imm4, evalOperand2Imm4] using hconst_kill (evalIsaOp c.op2 k1 k1)
    · rename_i d2
      simpa [evalCircuit2OpImm4, ha1, hb1, ha2, hb2, evalOperand1Imm4, evalOperand2Imm4] using hconst_kill (evalIsaOp c.op2 k1 d2.val)
    · rename_i d1
      simpa [evalCircuit2OpImm4, ha1, hb1, ha2, hb2, evalOperand1Imm4, evalOperand2Imm4] using (no_1op_fp4 c.op2 d1.val).2.1
    · rename_i d1
      simpa [evalCircuit2OpImm4, ha1, hb1, ha2, hb2, evalOperand1Imm4, evalOperand2Imm4] using hconst_kill (evalIsaOp c.op2 d1.val k1)
    · rename_i d1 d2
      simpa [evalCircuit2OpImm4, ha1, hb1, ha2, hb2, evalOperand1Imm4, evalOperand2Imm4] using hconst_kill (evalIsaOp c.op2 d1.val d2.val)
  all_goals
    -- Now `(c.a1, c.b1) ∈ allOp1PairsNonConst`!
    have hmem1 : (c.a1, c.b1) ∈ allOp1PairsNonConst := by
      simp [ha1, hb1, allOp1PairsNonConst, mem_allImms16]
    cases ha2 : c.a2 <;> cases hb2 : c.b2
    case inp.inp =>
      simpa [evalCircuit2OpImm4, ha2, hb2, evalOperand2Imm4] using (no_1op_fp4 c.op2 0).2.2
    case inp.imm d2 =>
      simpa [evalCircuit2OpImm4, ha2, hb2, evalOperand2Imm4] using (no_1op_fp4 c.op2 d2.val).1
    case imm.inp d1 =>
      simpa [evalCircuit2OpImm4, ha2, hb2, evalOperand2Imm4] using (no_1op_fp4 c.op2 d1.val).2.1
    case imm.imm d1 d2 =>
      simpa [evalCircuit2OpImm4, ha2, hb2, evalOperand2Imm4] using hconst_kill (evalIsaOp c.op2 d1.val d2.val)
    all_goals
      have hmem2 : (c.a2, c.b2) ∈ allOp2PairsReg1 := by
        simp [ha2, hb2, allOp2PairsReg1, mem_allImms16]
      have hchk : checkForOp1 c.op1 = true := by
        cases hop : c.op1
        · exact checkForOp1_add
        · exact checkForOp1_sub
        · exact checkForOp1_shl
        · exact checkForOp1_shr
        · exact checkForOp1_band
        · exact checkForOp1_bor
        · exact checkForOp1_bxor
      unfold checkForOp1 at hchk
      rw [List.all_eq_true] at hchk
      have h1 := hchk (c.a1, c.b1) hmem1
      rw [List.all_eq_true] at h1
      have h2 := h1 c.op2 (mem_allIsaOps c.op2)
      rw [List.all_eq_true] at h2
      have h3 := h2 (c.a2, c.b2) hmem2
      exact checkOp2WithR1_sound c h3

theorem thm_u8_2_swar_carry_split_and_fp4_e2m1 :
    (∀ {P : Nat} (w : Nat) (A B : Nat → Nat) (d : Fin P → Nat),
      (∀ i : Fin P, B (d i) ≤ A (d i)) →
      swarWord w B d ≤ swarWord w A d ∧
      swarWord w A d - swarWord w B d = packLanes w (fun i => A (d i) - B (d i)) ∧
      ((∀ i : Fin P, A (d i) - B (d i) < 2 ^ w) ↔
        (∀ i : Fin P, extractLane w i.val (swarWord w A d - swarWord w B d) = A (d i) - B (d i))) ∧
      ((∀ i : Fin P, A (d i) - B (d i) < 2 ^ w) →
        (swarWord w A d % 2 ^ (P * w) + 2 ^ (P * w) - swarWord w B d % 2 ^ (P * w)) % 2 ^ (P * w) =
          packLanes w (fun i => A (d i) - B (d i)) ∧
        ∀ i : Fin P,
          extractLane w i.val
            ((swarWord w A d % 2 ^ (P * w) + 2 ^ (P * w) - swarWord w B d % 2 ^ (P * w)) % 2 ^ (P * w)) =
            A (d i) - B (d i))) ∧
    (∀ {P : Nat} (w : Nat) (A : Nat → Nat) (d : Fin P → Nat),
      (∀ i : Fin P, A (d i) < 2 ^ w) ↔
        (∀ i : Fin P, extractLane w i.val (swarWord w A d) = A (d i))) ∧
    (let A : Nat → Nat := fun x => 6 * x
     let B : Nat → Nat := fun x => 2 * x + (x >>> 1)
     let d : Fin 2 → Nat := fun _ => 3
     16 ≤ A 3 ∧
     extractLane 4 0 (swarWord 4 A d) ≠ A 3 ∧
     swarWord 4 A d - swarWord 4 B d = packLanes 4 (fun i => A (d i) - B (d i)) ∧
     (swarWord 4 A d % 256 + 256 - swarWord 4 B d % 256) % 256 =
       packLanes 4 (fun i => A (d i) - B (d i))) ∧
    (∀ m : Fin 8,
      ((5 : Nat) >>> (7 - m.val)) + m.val = fp4E2M1Twice m ∧
      ((5 : Nat) >>> (7 ^^^ m.val)) + m.val = fp4E2M1Twice m) ∧
    (∀ c : Circuit2OpImm4, ∃ m : Fin 8, evalCircuit2OpImm4 c m ≠ fp4E2M1Twice m) := by
  refine ⟨?_, ?_, ?_, ?_, no_2op_fp4_circuit⟩
  · intro P w A B d hle
    have heq : swarWord w A d = swarWord w B d + packLanes w (fun i => A (d i) - B (d i)) := by
      unfold swarWord
      rw [← packLanes_add]
      congr 1
      funext i
      have := hle i
      omega
    have hsub : swarWord w A d - swarWord w B d = packLanes w (fun i => A (d i) - B (d i)) := by
      omega
    refine ⟨by omega, hsub, ?_, ?_⟩
    · constructor
      · intro hlt i
        rw [hsub]
        exact packLanes_extract w (fun j => A (d j) - B (d j)) hlt i
      · intro hex i
        rw [← hex i]
        exact extractLane_lt w i.val _
    · intro hlt
      have hlt_pack : packLanes w (fun i => A (d i) - B (d i)) < 2 ^ (P * w) :=
        packLanes_lt_pow w (fun i => A (d i) - B (d i)) hlt
      have hmod :
          (swarWord w A d % 2 ^ (P * w) + 2 ^ (P * w) - swarWord w B d % 2 ^ (P * w)) % 2 ^ (P * w) =
            packLanes w (fun i => A (d i) - B (d i)) :=
        mod_sub_eq_of_add_lt (2 ^ (P * w)) (swarWord w A d) (swarWord w B d)
          (packLanes w (fun i => A (d i) - B (d i))) (Nat.two_pow_pos _) heq hlt_pack
      refine ⟨hmod, fun i => ?_⟩
      rw [hmod]
      exact packLanes_extract w (fun j => A (d j) - B (d j)) hlt i
  · intro P w A d
    constructor
    · intro hlt i
      exact packLanes_extract w (fun j => A (d j)) hlt i
    · intro hex i
      rw [← hex i]
      exact extractLane_lt w i.val _
  · dsimp only
    decide
  · have h : ∀ m : Fin 8,
        ((5 : Nat) >>> (7 - m.val)) + m.val = fp4E2M1Twice m ∧
        ((5 : Nat) >>> (7 ^^^ m.val)) + m.val = fp4E2M1Twice m := by decide
    exact h

theorem thm_s0_ane_fp16_ftz_floor :
    (∀ b : BitVec 16, f16Exp b < 31 →
      (f16Exp b = 0 ↔ rabs (f16Val b) < (1 : Rat) / 16384)) ∧
    ((61 : Rat) / 1000000 < (1 : Rat) / 16384) ∧
    (∀ b : BitVec 16, f16Exp b < 31 → rabs (f16Val b) ≤ (61 : Rat) / 1000000 →
      f16Exp b = 0 ∧ f16ValFTZ b = 0) := by
  have habs_nn : ∀ b : BitVec 16, 0 ≤ f16AbsVal b := by
    intro b
    unfold f16AbsVal
    dsimp only
    split
    · exact (rat_le_div_iff (pow2Rat_pos 24)).mpr (by grind)
    · split
      · exact (rat_le_div_iff (pow2Rat_pos _)).mpr (by grind)
      · exact Rat.mul_nonneg (by grind) (by have := pow2Rat_pos (f16Exp b - 25); grind)
  have hrabs_val : ∀ b : BitVec 16, rabs (f16Val b) = f16AbsVal b := by
    intro b
    unfold f16Val
    have hnn := habs_nn b
    cases f16Sign b
    · simp only [Bool.false_eq_true, ↓reduceIte]; unfold rabs; simp [hnn]
    · simp only [↓reduceIte]; rw [rabs_neg]; unfold rabs; simp [hnn]
  have hiff : ∀ b : BitVec 16, f16Exp b < 31 →
      (f16Exp b = 0 ↔ rabs (f16Val b) < (1 : Rat) / 16384) := by
    intro b _
    rw [hrabs_val b]
    unfold f16AbsVal
    dsimp only
    have hm_lt : f16Mant b < 1024 := Nat.mod_lt _ (by decide)
    by_cases he : f16Exp b = 0
    · simp only [he, ↓reduceIte]
      have h1 : (f16Mant b : Rat) < 1024 := Rat.natCast_lt_natCast.mpr hm_lt
      have h24 : pow2Rat 24 = 16777216 := by decide
      rw [h24]
      grind
    · simp only [he, ↓reduceIte]
      have he1 : 1 ≤ f16Exp b := by omega
      have hge_floor : (1 : Rat) / 16384 ≤
          (if f16Exp b ≤ 25 then ((1024 + f16Mant b : Nat) : Rat) / pow2Rat (25 - f16Exp b)
           else ((1024 + f16Mant b : Nat) : Rat) * pow2Rat (f16Exp b - 25)) := by
        split
        · rename_i h25
          have hpow_le : pow2Rat (25 - f16Exp b) ≤ pow2Rat 24 := by
            unfold pow2Rat
            exact Rat.natCast_le_natCast.mpr (Nat.pow_le_pow_right (by omega) (by omega))
          have hnum : (1024 : Rat) ≤ ((1024 + f16Mant b : Nat) : Rat) := by
            change ((1024 : Nat) : Rat) ≤ ((1024 + f16Mant b : Nat) : Rat)
            exact Rat.natCast_le_natCast.mpr (by omega)
          have h24 : pow2Rat 24 = 16777216 := by decide
          rw [rat_le_div_iff (pow2Rat_pos (25 - f16Exp b))]
          grind
        · have hp : (1 : Rat) ≤ pow2Rat (f16Exp b - 25) := by
            unfold pow2Rat
            change ((1 : Nat) : Rat) ≤ ((2 ^ (f16Exp b - 25) : Nat) : Rat)
            exact Rat.natCast_le_natCast.mpr (Nat.two_pow_pos _)
          have hnum : (1024 : Rat) ≤ ((1024 + f16Mant b : Nat) : Rat) := by
            change ((1024 : Nat) : Rat) ≤ ((1024 + f16Mant b : Nat) : Rat)
            exact Rat.natCast_le_natCast.mpr (by omega)
          have hmul : (1024 : Rat) * 1 ≤ ((1024 + f16Mant b : Nat) : Rat) * pow2Rat (f16Exp b - 25) := by
            have h1 := Rat.mul_nonneg (by grind : 0 ≤ ((1024 + f16Mant b : Nat) : Rat) - 1024)
              (by grind : 0 ≤ pow2Rat (f16Exp b - 25))
            have h2 := Rat.mul_nonneg (by grind : (0 : Rat) ≤ 1024)
              (by grind : 0 ≤ pow2Rat (f16Exp b - 25) - 1)
            grind
          grind
      constructor
      · intro h0; exact False.elim h0
      · intro hlt; grind
  have h61 : (61 : Rat) / 1000000 < (1 : Rat) / 16384 := by grind
  refine ⟨hiff, h61, ?_⟩
  intro b hfin hle
  have hexp0 : f16Exp b = 0 := (hiff b hfin).mpr (by grind)
  exact ⟨hexp0, by unfold f16ValFTZ; simp [hexp0]⟩

theorem thm_s0_mxfp4_e8m0_overflow :
    (∀ e : BitVec 8, e.toNat < 255 → (65504 < e8m0Val e ↔ 143 ≤ e.toNat)) ∧
    (∀ e : BitVec 8, e.toNat < 255 → (255 ≤ e.toNat + 14 ↔ 241 ≤ e.toNat)) ∧
    countTrue (fun e : Fin 255 => decide (255 ≤ e.val + 14)) = 14 ∧
    (∀ e : BitVec 8, e.toNat = 241 →
      f32Sign (e8m0Shift14F32 e) = false ∧
      f32Exp (e8m0Shift14F32 e) = 255 ∧
      f32Mant (e8m0Shift14F32 e) = 0 ∧
      ¬ f32IsNaN (e8m0Shift14F32 e)) ∧
    (∀ e : BitVec 8, 242 ≤ e.toNat → e.toNat < 255 →
      f32Sign (e8m0Shift14F32 e) = true) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro e _
    unfold e8m0Val
    by_cases h127 : 127 ≤ e.toNat
    · simp only [h127, ↓reduceIte]
      constructor
      · intro hgt
        by_cases h143 : 143 ≤ e.toNat
        · exact h143
        · have hle15 : e.toNat - 127 ≤ 15 := by omega
          have hpow : pow2Rat (e.toNat - 127) ≤ pow2Rat 15 := by
            unfold pow2Rat
            exact Rat.natCast_le_natCast.mpr (Nat.pow_le_pow_right (by omega) hle15)
          have h15 : pow2Rat 15 = 32768 := by decide
          grind
      · intro h143
        have hge16 : 16 ≤ e.toNat - 127 := by omega
        have hpow : pow2Rat 16 ≤ pow2Rat (e.toNat - 127) := by
          unfold pow2Rat
          exact Rat.natCast_le_natCast.mpr (Nat.pow_le_pow_right (by omega) hge16)
        have h16 : pow2Rat 16 = 65536 := by decide
        grind
    · simp only [h127, ↓reduceIte]
      have hle1 : (1 : Rat) / pow2Rat (127 - e.toNat) ≤ 1 := by
        rw [rat_div_le_iff (pow2Rat_pos (127 - e.toNat))]
        unfold pow2Rat
        have h1 : (1 : Nat) ≤ 2 ^ (127 - e.toNat) := Nat.two_pow_pos _
        have h1' : (1 : Rat) ≤ ((2 ^ (127 - e.toNat) : Nat) : Rat) := Rat.natCast_le_natCast.mpr h1
        grind
      constructor <;> intro h <;> grind
  · intro e _; omega
  · have hc : countTrue (fun e : Fin 255 => decide (255 ≤ e.val + 14)) =
        countTrue (fun e : Fin 255 => decide (241 ≤ e.val ∧ e.val < 255)) :=
      countTrue_congr (fun e => by
        have : 255 ≤ e.val + 14 ↔ (241 ≤ e.val ∧ e.val < 255) := by omega
        simp [this])
    rw [hc, countTrue_range 255 241 255 (by omega)]
    decide
  · intro e he
    have htoNat : (e8m0Shift14F32 e).toNat = 255 * 2 ^ 23 := by
      unfold e8m0Shift14F32
      rw [BitVec.toNat_ofNat, he]
    refine ⟨?_, ?_, ?_, ?_⟩
    · unfold f32Sign; rw [BitVec.msb_eq_decide, htoNat]; simp
    · unfold f32Exp; rw [htoNat]
    · unfold f32Mant; rw [htoNat]
    · unfold f32IsNaN f32Mant; rw [htoNat]; intro ⟨_, hne⟩; exact hne (by omega)
  · intro e hge hlt
    have htoNat : (e8m0Shift14F32 e).toNat = (e.toNat + 14) * 2 ^ 23 := by
      unfold e8m0Shift14F32
      rw [BitVec.toNat_ofNat]
      exact Nat.mod_eq_of_lt (by omega)
    unfold f32Sign
    rw [BitVec.msb_eq_decide, htoNat]
    simp
    omega

theorem thm_s0_magic_bitor_q4_unpack :
    ∀ n : Fin 16,
      let bits : BitVec 16 := (0x6400#16) ||| (BitVec.ofNat 16 n.val)
      f16Exp bits = 25 ∧
      f16Val bits = (1024 : Rat) + (n.val : Rat) ∧
      f16Val bits - 1032 = ((n.val : Int) - 8 : Rat) := by
  intro n
  dsimp only
  have htoNat : ((0x6400#16) ||| (BitVec.ofNat 16 n.val)).toNat = 25600 + n.val := by
    have h16 : ∀ k : Fin 16, ((0x6400#16) ||| (BitVec.ofNat 16 k.val)).toNat = 25600 + k.val := by
      decide
    exact h16 n
  have hexp : f16Exp ((0x6400#16) ||| (BitVec.ofNat 16 n.val)) = 25 := by
    unfold f16Exp; rw [htoNat]; omega
  have hmant : f16Mant ((0x6400#16) ||| (BitVec.ofNat 16 n.val)) = n.val := by
    unfold f16Mant; rw [htoNat]; omega
  have hsign : f16Sign ((0x6400#16) ||| (BitVec.ofNat 16 n.val)) = false := by
    unfold f16Sign; rw [BitVec.msb_eq_decide, htoNat]; simp; omega
  have hval : f16Val ((0x6400#16) ||| (BitVec.ofNat 16 n.val)) = (1024 : Rat) + (n.val : Rat) := by
    unfold f16Val f16AbsVal
    rw [hsign, hexp, hmant]
    simp only [Bool.false_eq_true, ↓reduceIte, pow2Rat]
    have h1024 : ((1024 + n.val : Nat) : Rat) = 1024 + (n.val : Rat) := by grind
    have hdiv1 : ((1024 + n.val : Nat) : Rat) / ((2 ^ (25 - 25) : Nat) : Rat) = (1024 : Rat) + (n.val : Rat) := by
      rw [h1024]; grind
    simpa using hdiv1
  refine ⟨hexp, hval, ?_⟩
  rw [hval]
  have hcast : ((n.val : Int) : Rat) = (n.val : Rat) := rfl
  rw [hcast]
  grind

private theorem efMaxProp_nan_left (y : ExtFloat) : efMaxProp .nan y = .nan := by
  cases y <;> rfl

private theorem efMaxProp_nan_right (x : ExtFloat) : efMaxProp x .nan = .nan := by
  cases x <;> rfl

private theorem efReduceMaxProp_nan_init : ∀ xs : List ExtFloat, efReduceMaxProp .nan xs = .nan
  | [] => rfl
  | y :: ys => by
      simp only [efReduceMaxProp, List.foldl_cons, efMaxProp_nan_left]
      exact efReduceMaxProp_nan_init ys

private theorem efReduceMaxProp_of_mem_nan :
    ∀ (xs : List ExtFloat) (x : ExtFloat), .nan ∈ x :: xs → efReduceMaxProp x xs = .nan
  | [], x, hmem => by
      simp only [List.mem_singleton] at hmem
      subst hmem; rfl
  | y :: ys, x, hmem => by
      simp only [efReduceMaxProp, List.foldl_cons]
      simp only [List.mem_cons] at hmem
      rcases hmem with rfl | hmem'
      · rw [efMaxProp_nan_left]
        exact efReduceMaxProp_nan_init ys
      · rcases hmem' with rfl | hys
        · rw [efMaxProp_nan_right]
          exact efReduceMaxProp_nan_init ys
        · exact efReduceMaxProp_of_mem_nan ys (efMaxProp x y) (List.mem_cons_of_mem _ hys)

private theorem efMaxNum_ne_nan_of_left {x y : ExtFloat} (hx : x ≠ .nan) :
    efMaxNum x y ≠ .nan := by
  cases x <;> cases y <;> simp [efMaxNum] at hx ⊢

private theorem efMaxNum_ne_nan_of_right {x y : ExtFloat} (hy : y ≠ .nan) :
    efMaxNum x y ≠ .nan := by
  cases x <;> cases y <;> simp [efMaxNum] at hy ⊢

private theorem efReduceMaxNum_ne_nan_of_init :
    ∀ (xs : List ExtFloat) (x : ExtFloat), x ≠ .nan → efReduceMaxNum x xs ≠ .nan
  | [], _, hx => hx
  | y :: ys, x, hx => by
      simp only [efReduceMaxNum, List.foldl_cons]
      exact efReduceMaxNum_ne_nan_of_init ys (efMaxNum x y) (efMaxNum_ne_nan_of_left hx)

private theorem efReduceMaxNum_ne_nan_of_exists :
    ∀ (xs : List ExtFloat) (x : ExtFloat),
      (∃ y ∈ x :: xs, y ≠ .nan) → efReduceMaxNum x xs ≠ .nan
  | [], x, ⟨y, hy, hne⟩ => by
      simp only [List.mem_singleton] at hy
      subst hy; exact hne
  | z :: zs, x, ⟨y, hy, hne⟩ => by
      simp only [efReduceMaxNum, List.foldl_cons]
      simp only [List.mem_cons] at hy
      rcases hy with rfl | hy'
      · exact efReduceMaxNum_ne_nan_of_init zs (efMaxNum y z) (efMaxNum_ne_nan_of_left hne)
      · rcases hy' with rfl | hzs
        · exact efReduceMaxNum_ne_nan_of_init zs (efMaxNum x y) (efMaxNum_ne_nan_of_right hne)
        · exact efReduceMaxNum_ne_nan_of_exists zs (efMaxNum x z) ⟨y, List.mem_cons_of_mem _ hzs, hne⟩

theorem thm_s0_msl_inf_zero_guard_and_maxnum_nan :
    (∀ x : Rat,
      efGuardedMul false (.val x) = efMul (.val x) (.val 0) ∧
      efGuardedMul true (.val x) = efMul (.val x) (.val 1)) ∧
    (efGuardedMul false .posInf = .val 0 ∧
      efMul .posInf (.val 0) = .nan ∧
      efGuardedMul false .posInf ≠ efMul .posInf (.val 0)) ∧
    (efGuardedMul false .negInf = .val 0 ∧
      efMul .negInf (.val 0) = .nan ∧
      efGuardedMul false .negInf ≠ efMul .negInf (.val 0)) ∧
    (∀ (x : ExtFloat) (xs : List ExtFloat),
      .nan ∈ x :: xs → efReduceMaxProp x xs = .nan) ∧
    (∀ (x : ExtFloat) (xs : List ExtFloat),
      (∃ y ∈ x :: xs, y ≠ .nan) → efReduceMaxNum x xs ≠ .nan) ∧
    (efReduceMaxNum .nan [.val 0] = .val 0 ∧
      efReduceMaxProp .nan [.val 0] = .nan ∧
      efReduceMaxNum .nan [.val 0] ≠ efReduceMaxProp .nan [.val 0]) := by
  refine ⟨?_, by decide, by decide, ?_, ?_, by decide⟩
  · intro x
    simp only [efGuardedMul, efMul, Bool.false_eq_true, ↓reduceIte, ExtFloat.val.injEq]
    constructor <;> grind
  · intro x xs hmem
    exact efReduceMaxProp_of_mem_nan xs x hmem
  · intro x xs hex
    exact efReduceMaxNum_ne_nan_of_exists xs x hex

/-! ### Group 3: `U8.3` — `ZeroCloneGaaD`, `CanonBPE`, `EarlyExit14`, XOR `1+1`, SWA Scatter -/

private def pushTrace {Q Tok Obs : Type} (D : PureDFA Q Tok Obs) (q : Q) : List Tok → List Q
  | [] => []
  | t :: ts => pushTrace D (D.step q t) ts ++ [q]

private theorem pushTrace_length {Q Tok Obs : Type} (D : PureDFA Q Tok Obs) :
    ∀ (ts : List Tok) (q : Q), (pushTrace D q ts).length = ts.length
  | [], _ => rfl
  | t :: ts, q => by
      simp only [pushTrace, List.length_append, List.length_singleton, pushTrace_length D ts]
      rfl

private theorem undoPushList_cur {Q Tok Obs : Type} (D : PureDFA Q Tok Obs) (h_buf : Nat) :
    ∀ (ts : List Tok) (st : BoundedUndoState Q),
      (undoPushList D h_buf st ts).cur = dfaRun D st.cur ts
  | [], _ => rfl
  | t :: ts, st => undoPushList_cur D h_buf ts (undoPush D h_buf st t)

private theorem undoPushList_hist_prefix {Q Tok Obs : Type} (D : PureDFA Q Tok Obs) (h_buf : Nat) :
    ∀ (ts : List Tok) (st : BoundedUndoState Q) (pref tail : List Q),
      ts.length + pref.length ≤ h_buf →
      st.hist = pref ++ tail →
      ∃ tail' : List Q, (undoPushList D h_buf st ts).hist = pushTrace D st.cur ts ++ pref ++ tail'
  | [], st, pref, tail, _, hhist => ⟨tail, by simpa [undoPushList, pushTrace] using hhist⟩
  | t :: ts, st, pref, tail, hlen, hhist => by
      have htake : ((st.cur :: st.hist).take h_buf) =
          (st.cur :: pref) ++ tail.take (h_buf - (pref.length + 1)) := by
        rw [hhist]
        have h1 : (st.cur :: (pref ++ tail)) = (st.cur :: pref) ++ tail := rfl
        rw [h1, List.take_append]
        have hlen1 : (st.cur :: pref).length ≤ h_buf := by simp at hlen ⊢; omega
        rw [List.take_of_length_le hlen1]
        simp
      have ih := undoPushList_hist_prefix D h_buf ts (undoPush D h_buf st t)
        (st.cur :: pref) (tail.take (h_buf - (pref.length + 1)))
        (by simp at hlen ⊢; omega) (by simpa [undoPush] using htake)
      rcases ih with ⟨tail', htail'⟩
      refine ⟨tail', ?_⟩
      simpa [undoPushList, undoPush, pushTrace, List.append_assoc] using htail'

private theorem undoRollback_append {Q : Type} :
    ∀ (p : List Q) (q a : Q) (rest : List Q),
      undoRollback ⟨q, p ++ a :: rest⟩ (p.length + 1) = some ⟨a, rest⟩
  | [], _, _, _ => rfl
  | x :: xs, q, a, rest => by
      simp only [List.cons_append, List.length_cons, undoRollback, undoPop]
      exact undoRollback_append xs x a rest

theorem thm_u8_3_zeroclone_gaad_bisim_and_mutating_peek_ce :
    (∀ {Q Tok Obs : Type} (D : PureDFA Q Tok Obs) (h_buf : Nat)
      (st : BoundedUndoState Q) (spec_ts commit_ts : List Tok),
      spec_ts.length ≤ h_buf →
      ∃ st' : BoundedUndoState Q,
        undoRollback (undoPushList D h_buf st spec_ts) spec_ts.length = some st' ∧
        st'.cur = st.cur ∧
        D.peek (undoPushList D h_buf st' commit_ts).cur = D.peek (dfaRun D st.cur commit_ts)) ∧
    (let D : PureDFA Nat Nat Nat := ⟨fun q t => q + t, fun q => q⟩
     undoRollback (undoPushList D 1 ⟨0, []⟩ [1, 2]) 2 = none) ∧
    (let m0 : MutatingPeekMatcher := ⟨⟨0, by decide⟩, []⟩
     let m_after_spec : MutatingPeekMatcher := mpRollback1 (mpPush (mpPeek m0).2)
     (mpPeek m_after_spec).1 = false ∧ (mpPeek m0).1 = true) := by
  refine ⟨?_, by decide, by decide⟩
  intro Q Tok Obs D h_buf st spec_ts commit_ts hlen
  cases spec_ts with
  | nil =>
      refine ⟨st, rfl, rfl, ?_⟩
      rw [undoPushList_cur]
  | cons t ts =>
      have hpref := undoPushList_hist_prefix D h_buf (t :: ts) st [] st.hist
        (by simpa using hlen) (by simp)
      rcases hpref with ⟨tail', htail'⟩
      simp only [pushTrace, List.append_nil, List.append_assoc, List.singleton_append] at htail'
      let pushed := undoPushList D h_buf st (t :: ts)
      have hrb : undoRollback pushed (t :: ts).length = some ⟨st.cur, tail'⟩ := by
        have hlen_eq : (t :: ts).length = (pushTrace D (D.step st.cur t) ts).length + 1 := by
          rw [pushTrace_length]; rfl
        rw [hlen_eq]
        have hst : pushed = ⟨pushed.cur, pushTrace D (D.step st.cur t) ts ++ st.cur :: tail'⟩ := by
          cases hp : pushed with
          | mk c h =>
              have hhist_eq : h = pushTrace D (D.step st.cur t) ts ++ st.cur :: tail' := by
                have := congrArg BoundedUndoState.hist hp
                exact this.symm.trans htail'
              rw [hhist_eq]
        rw [hst]
        exact undoRollback_append (pushTrace D (D.step st.cur t) ts) pushed.cur st.cur tail'
      refine ⟨⟨st.cur, tail'⟩, hrb, rfl, ?_⟩
      rw [undoPushList_cur]

/-! #### `CanonBPE` & Unbounded Left-Ripple `ρ(T) = ∞` Helpers -/

private theorem hasAdjacentPair_append (a b : Nat) :
    ∀ (u v : List Nat),
      hasAdjacentPair a b (u ++ v) = (hasAdjacentPair a b u || hasAdjacentPair a b v || seamMatch a b u v)
  | [], v => by simp [hasAdjacentPair, seamMatch]
  | [x], [] => by simp [hasAdjacentPair, seamMatch]
  | [x], y :: ys => by simp [hasAdjacentPair, seamMatch, Bool.or_comm]
  | x :: y :: rest, v => by
      have ih := hasAdjacentPair_append a b (y :: rest) v
      have hseam : seamMatch a b (x :: y :: rest) v = seamMatch a b (y :: rest) v := by
        simp [seamMatch, List.getLast?_cons_cons]
      simp only [List.cons_append, hasAdjacentPair] at ih ⊢
      rw [ih, hseam]
      cases (x == a && y == b) <;> simp

private theorem applyRuleGreedy_length_le (r : BPERule) :
    ∀ w : List Nat, (applyRuleGreedy r w).length ≤ w.length
  | [] => Nat.le_refl 0
  | [_] => Nat.le_refl 1
  | x :: y :: rest => by
      simp only [applyRuleGreedy]
      split
      · have := applyRuleGreedy_length_le r rest
        simp; omega
      · have := applyRuleGreedy_length_le r (y :: rest)
        simp at this ⊢; omega

private theorem applyRuleGreedy_length_lt (r : BPERule) :
    ∀ w : List Nat, hasAdjacentPair r.lhs r.rhs w = true → (applyRuleGreedy r w).length < w.length
  | [], h => by simp [hasAdjacentPair] at h
  | [_], h => by simp [hasAdjacentPair] at h
  | x :: y :: rest, h => by
      simp only [hasAdjacentPair, Bool.or_eq_true] at h
      simp only [applyRuleGreedy]
      split
      · have := applyRuleGreedy_length_le r rest
        simp; omega
      · rename_i hne
        have hrest : hasAdjacentPair r.lhs r.rhs (y :: rest) = true := by
          rcases h with h1 | h2
          · exact absurd h1 hne
          · exact h2
        have := applyRuleGreedy_length_lt r (y :: rest) hrest
        simp at this ⊢; omega

private theorem bpeEncodeAux_length_le (rules : List BPERule) :
    ∀ (fuel : Nat) (w : List Nat), (bpeEncodeAux rules fuel w).length ≤ w.length
  | 0, _ => Nat.le_refl _
  | fuel + 1, w => by
      simp only [bpeEncodeAux]
      cases h : firstApplicableRule rules w with
      | none => exact Nat.le_refl _
      | some r =>
          exact Nat.le_trans (bpeEncodeAux_length_le rules fuel _) (applyRuleGreedy_length_le r w)

private theorem firstApplicableRule_none_iff :
    ∀ (rules : List BPERule) (w : List Nat),
      firstApplicableRule rules w = none ↔ ∀ r ∈ rules, hasAdjacentPair r.lhs r.rhs w = false
  | [], _ => by simp [firstApplicableRule]
  | r :: rs, w => by
      simp only [firstApplicableRule, List.mem_cons]
      cases h : hasAdjacentPair r.lhs r.rhs w
      · simp only [Bool.false_eq_true, ↓reduceIte]
        rw [firstApplicableRule_none_iff rs w]
        constructor
        · intro hall r' hr'
          rcases hr' with rfl | hmem
          · exact h
          · exact hall r' hmem
        · intro hall r' hr'; exact hall r' (Or.inr hr')
      · simp only [↓reduceIte, reduceCtorEq, false_iff]
        intro hall
        have hbad := hall r (Or.inl rfl)
        rw [h] at hbad
        exact Bool.false_ne_true hbad.symm

private theorem firstApplicableRule_some_mem :
    ∀ (rules : List BPERule) (w : List Nat) (r : BPERule),
      firstApplicableRule rules w = some r → r ∈ rules ∧ hasAdjacentPair r.lhs r.rhs w = true
  | [], _, _, h => by simp [firstApplicableRule] at h
  | r0 :: rs, w, r, h => by
      simp only [firstApplicableRule] at h
      cases hp : hasAdjacentPair r0.lhs r0.rhs w
      · simp only [hp, Bool.false_eq_true, ↓reduceIte] at h
        have ⟨hmem, hpair⟩ := firstApplicableRule_some_mem rs w r h
        exact ⟨List.mem_cons_of_mem _ hmem, hpair⟩
      · simp only [hp, ↓reduceIte, Option.some.injEq] at h
        subst h
        exact ⟨List.mem_cons_self .., hp⟩

private theorem applyRuleGreedy_aa_even :
    ∀ k : Nat, applyRuleGreedy ⟨0, 0, 1⟩ (List.replicate (2 * k) 0) = List.replicate k 1
  | 0 => rfl
  | k + 1 => by
      have hrep : List.replicate (2 * (k + 1)) 0 = 0 :: 0 :: List.replicate (2 * k) 0 := by
        have : 2 * (k + 1) = (2 * k) + 1 + 1 := by omega
        rw [this, List.replicate_succ, List.replicate_succ]
      rw [hrep]
      simp only [applyRuleGreedy, beq_self_eq_true, Bool.and_self, ↓reduceIte]
      rw [applyRuleGreedy_aa_even k, List.replicate_succ]

private theorem applyRuleGreedy_aa_odd :
    ∀ k : Nat, applyRuleGreedy ⟨0, 0, 1⟩ (0 :: List.replicate (2 * k) 0) = List.replicate k 1 ++ [0]
  | 0 => rfl
  | k + 1 => by
      have hrep : List.replicate (2 * (k + 1)) 0 = 0 :: 0 :: List.replicate (2 * k) 0 := by
        have : 2 * (k + 1) = (2 * k) + 1 + 1 := by omega
        rw [this, List.replicate_succ, List.replicate_succ]
      rw [hrep]
      simp only [applyRuleGreedy, beq_self_eq_true, Bool.and_self, ↓reduceIte]
      rw [applyRuleGreedy_aa_odd k, List.replicate_succ, List.cons_append]

private theorem hasAdj00_rep1 : ∀ k : Nat, hasAdjacentPair 0 0 (List.replicate k 1) = false
  | 0 => rfl
  | 1 => rfl
  | k + 2 => by
      rw [List.replicate_succ, List.replicate_succ]
      simp only [hasAdjacentPair]
      exact hasAdj00_rep1 (k + 1)

private theorem hasAdj00_rep1_snoc0 :
    ∀ k : Nat, hasAdjacentPair 0 0 (List.replicate k 1 ++ [0]) = false
  | 0 => rfl
  | 1 => rfl
  | k + 2 => by
      rw [List.replicate_succ, List.replicate_succ, List.cons_append, List.cons_append]
      simp only [hasAdjacentPair]
      have ih := hasAdj00_rep1_snoc0 (k + 1)
      rw [List.replicate_succ, List.cons_append] at ih
      simpa using ih

private theorem bpeEncodeAux_none_fixed (rules : List BPERule) (w : List Nat)
    (hnone : firstApplicableRule rules w = none) :
    ∀ fuel : Nat, bpeEncodeAux rules fuel w = w
  | 0 => rfl
  | fuel + 1 => by simp [bpeEncodeAux, hnone]

private theorem applyRuleGreedy_eq_self_of_no_adj (r : BPERule) :
    ∀ w : List Nat, hasAdjacentPair r.lhs r.rhs w = false → applyRuleGreedy r w = w
  | [], _ => rfl
  | [_], _ => rfl
  | x :: y :: rest, h => by
      simp only [hasAdjacentPair, Bool.or_eq_false_iff] at h
      simp only [applyRuleGreedy, h.1, Bool.false_eq_true, ↓reduceIte]
      rw [applyRuleGreedy_eq_self_of_no_adj r (y :: rest) h.2]

private theorem bpeEncodeAux_eq_of_ge (rules : List BPERule) :
    ∀ (n : Nat) (w : List Nat) (fuel : Nat),
      w.length ≤ n → w.length ≤ fuel →
      bpeEncodeAux rules fuel w = bpeEncodeAux rules w.length w
  | 0, w, fuel, hle, _ => by
      cases w with
      | nil =>
          have hnone : firstApplicableRule rules [] = none := by
            rw [firstApplicableRule_none_iff]
            intro r _; rfl
          rw [bpeEncodeAux_none_fixed rules [] hnone fuel, bpeEncodeAux_none_fixed rules [] hnone [].length]
      | cons _ _ => simp at hle
  | n + 1, w, fuel, hle, hfuel => by
      cases hfar : firstApplicableRule rules w with
      | none =>
          rw [bpeEncodeAux_none_fixed rules w hfar fuel, bpeEncodeAux_none_fixed rules w hfar w.length]
      | some r =>
          have ⟨_, hpair⟩ := firstApplicableRule_some_mem rules w r hfar
          have hlt : (applyRuleGreedy r w).length < w.length := applyRuleGreedy_length_lt r w hpair
          have hstep : ∀ (f : Nat) (u : List Nat),
              bpeEncodeAux rules (f + 1) u =
                match firstApplicableRule rules u with
                | none => u
                | some r' => bpeEncodeAux rules f (applyRuleGreedy r' u) := fun _ _ => rfl
          have hf1 : fuel = (fuel - 1) + 1 := by omega
          have hw1 : w.length = (w.length - 1) + 1 := by omega
          conv => lhs; rw [hf1, hstep, hfar]
          conv => rhs; rw [hw1, hstep, hfar]
          dsimp only
          rw [bpeEncodeAux_eq_of_ge rules n (applyRuleGreedy r w) (fuel - 1) (by omega) (by omega)]
          rw [bpeEncodeAux_eq_of_ge rules n (applyRuleGreedy r w) (w.length - 1) (by omega) (by omega)]

private theorem bpeEncode_step (rules : List BPERule) (w : List Nat) (r : BPERule)
    (hfar : firstApplicableRule rules w = some r) :
    bpeEncode rules w = bpeEncode rules (applyRuleGreedy r w) := by
  have ⟨_, hpair⟩ := firstApplicableRule_some_mem rules w r hfar
  have hlt : (applyRuleGreedy r w).length < w.length := applyRuleGreedy_length_lt r w hpair
  unfold bpeEncode
  have hstep : ∀ (f : Nat) (u : List Nat),
      bpeEncodeAux rules (f + 1) u =
        match firstApplicableRule rules u with
        | none => u
        | some r' => bpeEncodeAux rules f (applyRuleGreedy r' u) := fun _ _ => rfl
  have hw1 : w.length = (w.length - 1) + 1 := by omega
  conv => lhs; rw [hw1, hstep, hfar]
  exact bpeEncodeAux_eq_of_ge rules (applyRuleGreedy r w).length (applyRuleGreedy r w) (w.length - 1)
    (Nat.le_refl _) (by omega)

private theorem bpeEncode_none (rules : List BPERule) (w : List Nat)
    (hnone : firstApplicableRule rules w = none) :
    bpeEncode rules w = w :=
  bpeEncodeAux_none_fixed rules w hnone w.length

private theorem endsUnconsumed_of_no_adj_and_getLast (r : BPERule) :
    ∀ u : List Nat, hasAdjacentPair r.lhs r.rhs u = false → u.getLast? = some r.lhs →
      endsUnconsumed r u = true
  | [], _, hlast => by simp at hlast
  | [x], _, hlast => by
      simp only [List.getLast?_singleton, Option.some.injEq] at hlast
      subst hlast
      simp [endsUnconsumed]
  | x :: y :: rest, hadj, hlast => by
      simp only [hasAdjacentPair, Bool.or_eq_false_iff] at hadj
      simp only [List.getLast?_cons_cons] at hlast
      simp only [endsUnconsumed, hadj.1, Bool.false_eq_true, ↓reduceIte]
      exact endsUnconsumed_of_no_adj_and_getLast r (y :: rest) hadj.2 hlast

private theorem applyRuleGreedy_append_of_not_cross (r : BPERule) :
    ∀ (n : Nat) (u v : List Nat), u.length ≤ n →
      (endsUnconsumed r u && (v.head? == some r.rhs)) = false →
      applyRuleGreedy r (u ++ v) = applyRuleGreedy r u ++ applyRuleGreedy r v
  | _, [], v, _, _ => rfl
  | _, [x], [], _, _ => by simp [applyRuleGreedy]
  | _, [x], y :: ys, _, hnc => by
      have hnc' : (x == r.lhs && y == r.rhs) = false := by
        simpa [endsUnconsumed] using hnc
      simp only [List.singleton_append, applyRuleGreedy, hnc', Bool.false_eq_true, ↓reduceIte]
  | 0, _ :: _ :: _, _, hle, _ => by simp at hle
  | n + 1, x :: y :: rest, v, hle, hnc => by
      simp only [List.cons_append, applyRuleGreedy]
      simp only [endsUnconsumed] at hnc
      cases hxy : (x == r.lhs && y == r.rhs)
      · simp only [hxy, Bool.false_eq_true, ↓reduceIte] at hnc ⊢
        have ih := applyRuleGreedy_append_of_not_cross r n (y :: rest) v (by simp at hle ⊢; omega) hnc
        simpa [List.cons_append] using congrArg (List.cons x) ih
      · simp only [hxy, ↓reduceIte] at hnc ⊢
        have ih := applyRuleGreedy_append_of_not_cross r n rest v (by simp at hle ⊢; omega) hnc
        simpa [List.cons_append] using congrArg (List.cons r.out) ih

private theorem sumTokLen_applyRuleGreedy (tokLen : Nat → Nat) (r : BPERule)
    (hadd : tokLen r.out = tokLen r.lhs + tokLen r.rhs) :
    ∀ (n : Nat) (w : List Nat), w.length ≤ n →
      sumTokLen tokLen (applyRuleGreedy r w) = sumTokLen tokLen w
  | _, [], _ => rfl
  | _, [_], _ => rfl
  | 0, _ :: _ :: _, hle => by simp at hle
  | n + 1, x :: y :: rest, hle => by
      simp only [applyRuleGreedy]
      cases hxy : (x == r.lhs && y == r.rhs)
      · simp only [Bool.false_eq_true, ↓reduceIte, sumTokLen]
        have ih := sumTokLen_applyRuleGreedy tokLen r hadd n (y :: rest) (by simp at hle ⊢; omega)
        simp only [sumTokLen] at ih
        omega
      · simp only [↓reduceIte, sumTokLen]
        simp only [Bool.and_eq_true, beq_iff_eq] at hxy
        rcases hxy with ⟨rfl, rfl⟩
        have ih := sumTokLen_applyRuleGreedy tokLen r hadd n rest (by simp at hle ⊢; omega)
        omega

private theorem sumTokLen_bpeEncodeAux (rules : List BPERule) (tokLen : Nat → Nat)
    (hadd : ∀ r ∈ rules, tokLen r.out = tokLen r.lhs + tokLen r.rhs) :
    ∀ (fuel : Nat) (w : List Nat), sumTokLen tokLen (bpeEncodeAux rules fuel w) = sumTokLen tokLen w
  | 0, _ => rfl
  | fuel + 1, w => by
      have hstep : bpeEncodeAux rules (fuel + 1) w =
          match firstApplicableRule rules w with
          | none => w
          | some r => bpeEncodeAux rules fuel (applyRuleGreedy r w) := rfl
      rw [hstep]
      cases hfar : firstApplicableRule rules w with
      | none => rfl
      | some r =>
          have ⟨hmem, _⟩ := firstApplicableRule_some_mem rules w r hfar
          rw [sumTokLen_bpeEncodeAux rules tokLen hadd fuel (applyRuleGreedy r w)]
          exact sumTokLen_applyRuleGreedy tokLen r (hadd r hmem) w.length w (Nat.le_refl _)

private theorem hasCutAt_of_applyRuleGreedy (tokLen : Nat → Nat) (r : BPERule)
    (hadd : tokLen r.out = tokLen r.lhs + tokLen r.rhs) :
    ∀ (n : Nat) (w : List Nat) (L : Nat), w.length ≤ n →
      HasCutAt tokLen (applyRuleGreedy r w) L → HasCutAt tokLen w L
  | _, [], _, _, h => h
  | _, [_], _, _, h => h
  | 0, _ :: _ :: _, _, hle, _ => by simp at hle
  | n + 1, x :: y :: rest, L, hle, hcut => by
      simp only [applyRuleGreedy] at hcut
      cases hxy : (x == r.lhs && y == r.rhs)
      · simp only [hxy, Bool.false_eq_true, ↓reduceIte] at hcut
        rcases hcut with ⟨p, s, heq, hlen⟩
        cases p with
        | nil =>
            simp only [sumTokLen] at hlen
            exact ⟨[], x :: y :: rest, rfl, hlen⟩
        | cons z p' =>
            simp only [List.cons_append, List.cons.injEq] at heq
            rcases heq with ⟨rfl, htail⟩
            simp only [sumTokLen] at hlen
            have ih := hasCutAt_of_applyRuleGreedy tokLen r hadd n (y :: rest) (sumTokLen tokLen p')
              (by simp at hle ⊢; omega) ⟨p', s, htail, rfl⟩
            rcases ih with ⟨p0, s0, hrest, hlen0⟩
            refine ⟨x :: p0, s0, ?_, ?_⟩
            · simp only [List.cons_append, hrest]
            · simp only [sumTokLen, hlen0, hlen]
      · simp only [hxy, ↓reduceIte] at hcut
        simp only [Bool.and_eq_true, beq_iff_eq] at hxy
        rcases hxy with ⟨rfl, rfl⟩
        rcases hcut with ⟨p, s, heq, hlen⟩
        cases p with
        | nil =>
            simp only [sumTokLen] at hlen
            exact ⟨[], r.lhs :: r.rhs :: rest, rfl, hlen⟩
        | cons z p' =>
            simp only [List.cons_append, List.cons.injEq] at heq
            rcases heq with ⟨rfl, htail⟩
            simp only [sumTokLen] at hlen
            have ih := hasCutAt_of_applyRuleGreedy tokLen r hadd n rest (sumTokLen tokLen p')
              (by simp at hle ⊢; omega) ⟨p', s, htail, rfl⟩
            rcases ih with ⟨p0, s0, hrest, hlen0⟩
            refine ⟨r.lhs :: r.rhs :: p0, s0, ?_, ?_⟩
            · simp only [List.cons_append, hrest]
            · simp only [sumTokLen, hlen0]; omega

private theorem hasCutAt_of_bpeEncodeAux (rules : List BPERule) (tokLen : Nat → Nat)
    (hadd : ∀ r ∈ rules, tokLen r.out = tokLen r.lhs + tokLen r.rhs) :
    ∀ (fuel : Nat) (w : List Nat) (L : Nat),
      HasCutAt tokLen (bpeEncodeAux rules fuel w) L → HasCutAt tokLen w L
  | 0, _, _, h => h
  | fuel + 1, w, L, h => by
      have hstep : bpeEncodeAux rules (fuel + 1) w =
          match firstApplicableRule rules w with
          | none => w
          | some r => bpeEncodeAux rules fuel (applyRuleGreedy r w) := rfl
      rw [hstep] at h
      cases hfar : firstApplicableRule rules w with
      | none => simpa [hfar] using h
      | some r =>
          simp only [hfar] at h
          have ⟨hmem, _⟩ := firstApplicableRule_some_mem rules w r hfar
          have h1 := hasCutAt_of_bpeEncodeAux rules tokLen hadd fuel (applyRuleGreedy r w) L h
          exact hasCutAt_of_applyRuleGreedy tokLen r (hadd r hmem) w.length w L (Nat.le_refl _) h1

private theorem applyRuleGreedy_append_destroys_cut (tokLen : Nat → Nat) (r : BPERule)
    (hpos : ∀ x : Nat, 0 < tokLen x) (hadd : tokLen r.out = tokLen r.lhs + tokLen r.rhs) :
    ∀ (n : Nat) (u v : List Nat), u.length ≤ n →
      endsUnconsumed r u = true → v.head? = some r.rhs →
      ¬ HasCutAt tokLen (applyRuleGreedy r (u ++ v)) (sumTokLen tokLen u)
  | _, [], _, _, hend, _ => by simp [endsUnconsumed] at hend
  | _, [x], v, _, hend, hhead => by
      simp only [endsUnconsumed, beq_iff_eq] at hend
      subst hend
      cases v with
      | nil => simp at hhead
      | cons y ys =>
          simp only [List.head?_cons, Option.some.injEq] at hhead
          subst hhead
          intro ⟨p, s, heq, hlen⟩
          simp only [List.singleton_append, applyRuleGreedy, beq_self_eq_true, Bool.and_self,
            ↓reduceIte] at heq
          simp only [sumTokLen, Nat.add_zero] at hlen
          cases p with
          | nil =>
              simp only [sumTokLen] at hlen
              have := hpos r.lhs; omega
          | cons z p' =>
              simp only [List.cons_append, List.cons.injEq] at heq
              rcases heq with ⟨rfl, _⟩
              simp only [sumTokLen] at hlen
              have := hpos r.rhs; omega
  | 0, _ :: _ :: _, _, hle, _, _ => by simp at hle
  | n + 1, x :: y :: rest, v, hle, hend, hhead => by
      intro ⟨p, s, heq, hlen⟩
      simp only [List.cons_append, applyRuleGreedy] at heq
      simp only [endsUnconsumed] at hend
      cases hxy : (x == r.lhs && y == r.rhs)
      · simp only [hxy, Bool.false_eq_true, ↓reduceIte] at hend heq
        simp only [sumTokLen] at hlen
        cases p with
        | nil =>
            simp only [sumTokLen] at hlen
            have := hpos x; omega
        | cons z p' =>
            simp only [List.cons_append, List.cons.injEq] at heq
            rcases heq with ⟨rfl, htail⟩
            simp only [sumTokLen] at hlen
            have hcut : HasCutAt tokLen (applyRuleGreedy r ((y :: rest) ++ v))
                (sumTokLen tokLen (y :: rest)) :=
              ⟨p', s, by simpa [List.cons_append] using htail, by simp only [sumTokLen]; omega⟩
            exact applyRuleGreedy_append_destroys_cut tokLen r hpos hadd n (y :: rest) v
              (by simp at hle ⊢; omega) hend hhead hcut
      · simp only [hxy, ↓reduceIte] at hend heq
        simp only [Bool.and_eq_true, beq_iff_eq] at hxy
        rcases hxy with ⟨rfl, rfl⟩
        simp only [sumTokLen] at hlen
        cases p with
        | nil =>
            simp only [sumTokLen] at hlen
            have := hpos r.lhs; omega
        | cons z p' =>
            simp only [List.cons_append, List.cons.injEq] at heq
            rcases heq with ⟨rfl, htail⟩
            simp only [sumTokLen] at hlen
            have hcut : HasCutAt tokLen (applyRuleGreedy r (rest ++ v)) (sumTokLen tokLen rest) :=
              ⟨p', s, htail, by omega⟩
            exact applyRuleGreedy_append_destroys_cut tokLen r hpos hadd n rest v
              (by simp at hle ⊢; omega) hend hhead hcut

private theorem nextSyncStep_done :
    ∀ (rules : List BPERule) (u v : List Nat),
      nextSyncStep rules u v = .done →
      firstApplicableRule rules u = none ∧
      firstApplicableRule rules v = none ∧
      firstApplicableRule rules (u ++ v) = none
  | [], _, _, _ => ⟨rfl, rfl, rfl⟩
  | r0 :: rs, u, v, h => by
      simp only [nextSyncStep] at h
      cases huv : (hasAdjacentPair r0.lhs r0.rhs u || hasAdjacentPair r0.lhs r0.rhs v)
      · simp only [huv, Bool.false_eq_true, ↓reduceIte] at h
        cases hsm : seamMatch r0.lhs r0.rhs u v
        · simp only [hsm, Bool.false_eq_true, ↓reduceIte] at h
          simp only [Bool.or_eq_false_iff] at huv
          have happ : hasAdjacentPair r0.lhs r0.rhs (u ++ v) = false := by
            rw [hasAdjacentPair_append, huv.1, huv.2, hsm]; rfl
          have ih := nextSyncStep_done rs u v h
          simp only [firstApplicableRule, huv.1, huv.2, happ, Bool.false_eq_true, ↓reduceIte]
          exact ih
        · simp [hsm] at h
      · simp only [huv, ↓reduceIte] at h
        split at h <;> cases h

private theorem nextSyncStep_internal :
    ∀ (rules : List BPERule) (u v : List Nat) (r : BPERule),
      nextSyncStep rules u v = .internal r →
      r ∈ rules ∧
      firstApplicableRule rules (u ++ v) = some r ∧
      (hasAdjacentPair r.lhs r.rhs u = true ∨ hasAdjacentPair r.lhs r.rhs v = true) ∧
      (hasAdjacentPair r.lhs r.rhs u = true → firstApplicableRule rules u = some r) ∧
      (hasAdjacentPair r.lhs r.rhs v = true → firstApplicableRule rules v = some r) ∧
      (endsUnconsumed r u && (v.head? == some r.rhs)) = false
  | [], _, _, _, h => by simp [nextSyncStep] at h
  | r0 :: rs, u, v, r, h => by
      simp only [nextSyncStep] at h
      cases huv : (hasAdjacentPair r0.lhs r0.rhs u || hasAdjacentPair r0.lhs r0.rhs v)
      · simp only [huv, Bool.false_eq_true, ↓reduceIte] at h
        cases hsm : seamMatch r0.lhs r0.rhs u v
        · simp only [hsm, Bool.false_eq_true, ↓reduceIte] at h
          simp only [Bool.or_eq_false_iff] at huv
          have happ : hasAdjacentPair r0.lhs r0.rhs (u ++ v) = false := by
            rw [hasAdjacentPair_append, huv.1, huv.2, hsm]; rfl
          have ⟨hmem, hfar, hor, hfu, hfv, hnc⟩ := nextSyncStep_internal rs u v r h
          refine ⟨List.mem_cons_of_mem _ hmem, ?_, hor, ?_, ?_, hnc⟩
          · simp only [firstApplicableRule, happ, Bool.false_eq_true, ↓reduceIte]; exact hfar
          · intro hu; simp only [firstApplicableRule, huv.1, Bool.false_eq_true, ↓reduceIte]; exact hfu hu
          · intro hv; simp only [firstApplicableRule, huv.2, Bool.false_eq_true, ↓reduceIte]; exact hfv hv
        · simp [hsm] at h
      · simp only [huv, ↓reduceIte] at h
        cases hcross : (endsUnconsumed r0 u && (v.head? == some r0.rhs))
        · simp only [hcross, Bool.false_eq_true, ↓reduceIte, BPETraceStep.internal.injEq] at h
          subst h
          have happ : hasAdjacentPair r0.lhs r0.rhs (u ++ v) = true := by
            rw [hasAdjacentPair_append, huv]; rfl
          simp only [Bool.or_eq_true] at huv
          refine ⟨List.mem_cons_self .., ?_, huv, ?_, ?_, hcross⟩
          · simp only [firstApplicableRule, happ, ↓reduceIte]
          · intro hu; simp only [firstApplicableRule, hu, ↓reduceIte]
          · intro hv; simp only [firstApplicableRule, hv, ↓reduceIte]
        · simp [hcross] at h

private theorem nextSyncStep_crossSeam :
    ∀ (rules : List BPERule) (u v : List Nat),
      nextSyncStep rules u v = .crossSeam →
      ∃ r ∈ rules,
        firstApplicableRule rules (u ++ v) = some r ∧
        endsUnconsumed r u = true ∧
        v.head? = some r.rhs
  | [], _, _, h => by simp [nextSyncStep] at h
  | r0 :: rs, u, v, h => by
      simp only [nextSyncStep] at h
      cases huv : (hasAdjacentPair r0.lhs r0.rhs u || hasAdjacentPair r0.lhs r0.rhs v)
      · simp only [huv, Bool.false_eq_true, ↓reduceIte] at h
        cases hsm : seamMatch r0.lhs r0.rhs u v
        · simp only [hsm, Bool.false_eq_true, ↓reduceIte] at h
          simp only [Bool.or_eq_false_iff] at huv
          have happ : hasAdjacentPair r0.lhs r0.rhs (u ++ v) = false := by
            rw [hasAdjacentPair_append, huv.1, huv.2, hsm]; rfl
          rcases nextSyncStep_crossSeam rs u v h with ⟨r, hmem, hfar, hend, hhead⟩
          refine ⟨r, List.mem_cons_of_mem _ hmem, ?_, hend, hhead⟩
          simp only [firstApplicableRule, happ, Bool.false_eq_true, ↓reduceIte]
          exact hfar
        · simp only [Bool.or_eq_false_iff] at huv
          have happ : hasAdjacentPair r0.lhs r0.rhs (u ++ v) = true := by
            rw [hasAdjacentPair_append, hsm]; simp
          unfold seamMatch at hsm
          cases hlast : u.getLast? <;> cases hhead : v.head?
          · simp [hlast, hhead] at hsm
          · simp [hlast, hhead] at hsm
          · simp [hlast, hhead] at hsm
          · rename_i a b
            simp only [hlast, hhead, Bool.and_eq_true, beq_iff_eq] at hsm
            rcases hsm with ⟨rfl, rfl⟩
            have hend : endsUnconsumed r0 u = true :=
              endsUnconsumed_of_no_adj_and_getLast r0 u huv.1 hlast
            refine ⟨r0, List.mem_cons_self .., ?_, hend, rfl⟩
            simp only [firstApplicableRule, happ, ↓reduceIte]
      · simp only [huv, ↓reduceIte] at h
        cases hcross : (endsUnconsumed r0 u && (v.head? == some r0.rhs))
        · simp [hcross] at h
        · have happ : hasAdjacentPair r0.lhs r0.rhs (u ++ v) = true := by
            rw [hasAdjacentPair_append, huv]; rfl
          simp only [Bool.and_eq_true, beq_iff_eq] at hcross
          refine ⟨r0, List.mem_cons_self .., ?_, hcross.1, hcross.2⟩
          simp only [firstApplicableRule, happ, ↓reduceIte]

private theorem bpeEncode_append_iff_traceAux (rules : List BPERule) (tokLen : Nat → Nat)
    (hpos : ∀ x : Nat, 0 < tokLen x)
    (hadd : ∀ r ∈ rules, tokLen r.out = tokLen r.lhs + tokLen r.rhs) :
    ∀ (k : Nat) (u v : List Nat) (fuel : Nat),
      u.length + v.length ≤ k → u.length + v.length < fuel →
      (bpeEncode rules (u ++ v) = bpeEncode rules u ++ bpeEncode rules v ↔
        noCrossSeamAlongTraceAux rules fuel u v = true)
  | k, u, v, fuel, hk, hfuel => by
      have hf1 : fuel = (fuel - 1) + 1 := by omega
      have htrace : noCrossSeamAlongTraceAux rules fuel u v =
          match nextSyncStep rules u v with
          | .done => true
          | .crossSeam => false
          | .internal r => noCrossSeamAlongTraceAux rules (fuel - 1) (applyRuleGreedy r u) (applyRuleGreedy r v) := by
        conv => lhs; rw [hf1]
        rfl
      rw [htrace]
      cases hstep : nextSyncStep rules u v with
      | done =>
          have ⟨hfu, hfv, hfuv⟩ := nextSyncStep_done rules u v hstep
          rw [bpeEncode_none rules (u ++ v) hfuv, bpeEncode_none rules u hfu, bpeEncode_none rules v hfv]
          simp
      | crossSeam =>
          simp only [Bool.false_eq_true, iff_false]
          intro heq
          rcases nextSyncStep_crossSeam rules u v hstep with ⟨r, hmem, hfar, hend, hhead⟩
          have hcut_rhs : HasCutAt tokLen (bpeEncode rules u ++ bpeEncode rules v) (sumTokLen tokLen u) :=
            ⟨bpeEncode rules u, bpeEncode rules v, rfl,
              sumTokLen_bpeEncodeAux rules tokLen hadd u.length u⟩
          rw [← heq, bpeEncode_step rules (u ++ v) r hfar] at hcut_rhs
          have hcut_step : HasCutAt tokLen (applyRuleGreedy r (u ++ v)) (sumTokLen tokLen u) :=
            hasCutAt_of_bpeEncodeAux rules tokLen hadd _ _ _ hcut_rhs
          exact applyRuleGreedy_append_destroys_cut tokLen r hpos (hadd r hmem) u.length u v
            (Nat.le_refl _) hend hhead hcut_step
      | internal r =>
          have ⟨_, hfar_uv, hor, hfu, hfv, hnc⟩ := nextSyncStep_internal rules u v r hstep
          have happ_eq : applyRuleGreedy r (u ++ v) = applyRuleGreedy r u ++ applyRuleGreedy r v :=
            applyRuleGreedy_append_of_not_cross r u.length u v (Nat.le_refl _) hnc
          have huv_step : bpeEncode rules (u ++ v) = bpeEncode rules (applyRuleGreedy r u ++ applyRuleGreedy r v) := by
            rw [bpeEncode_step rules (u ++ v) r hfar_uv, happ_eq]
          have hu_step : bpeEncode rules u = bpeEncode rules (applyRuleGreedy r u) := by
            cases hadj : hasAdjacentPair r.lhs r.rhs u
            · rw [applyRuleGreedy_eq_self_of_no_adj r u hadj]
            · exact bpeEncode_step rules u r (hfu hadj)
          have hv_step : bpeEncode rules v = bpeEncode rules (applyRuleGreedy r v) := by
            cases hadj : hasAdjacentPair r.lhs r.rhs v
            · rw [applyRuleGreedy_eq_self_of_no_adj r v hadj]
            · exact bpeEncode_step rules v r (hfv hadj)
          have hlt_len : (applyRuleGreedy r u).length + (applyRuleGreedy r v).length < u.length + v.length := by
            rcases hor with hu | hv
            · have h1 := applyRuleGreedy_length_lt r u hu
              have h2 := applyRuleGreedy_length_le r v
              omega
            · have h1 := applyRuleGreedy_length_le r u
              have h2 := applyRuleGreedy_length_lt r v hv
              omega
          rw [huv_step, hu_step, hv_step]
          cases k with
          | zero => omega
          | succ k' =>
              exact bpeEncode_append_iff_traceAux rules tokLen hpos hadd k'
                (applyRuleGreedy r u) (applyRuleGreedy r v) (fuel - 1) (by omega) (by omega)

theorem thm_u8_3_canon_bpe_iff_r14a_ce_and_infinite_ripple :
    (∀ (rules : List BPERule) (tokLen : Nat → Nat),
      (∀ x : Nat, 0 < tokLen x) →
      (∀ r ∈ rules, tokLen r.out = tokLen r.lhs + tokLen r.rhs) →
      ∀ (raw_u raw_v : List Nat),
        bpeEncode rules (raw_u ++ raw_v) = bpeEncode rules raw_u ++ bpeEncode rules raw_v ↔
          NoCrossSeamAlongTrace rules raw_u raw_v = true) ∧
    (∀ (rules : List BPERule) (u v : List Nat),
      NoApplicableMerge rules u → NoApplicableMerge rules v →
      (bpeEncode rules (u ++ v) = u ++ v ↔ ¬ SeamMergeable rules u v)) ∧
    (let rulesR14 : List BPERule := [⟨0, 1, 4⟩, ⟨2, 3, 5⟩, ⟨4, 5, 6⟩]
     bpeEncode rulesR14 [0, 1] = [4] ∧
     bpeEncode rulesR14 [2, 3] = [5] ∧
     ¬ SeamMergeable rulesR14 [0, 1] [2, 3] ∧
     bpeEncode rulesR14 ([0, 1] ++ [2, 3]) = [6] ∧
     bpeEncode rulesR14 ([0, 1] ++ [2, 3]) ≠ bpeEncode rulesR14 [0, 1] ++ bpeEncode rulesR14 [2, 3] ∧
     NoCrossSeamAlongTrace rulesR14 [0, 1] [2, 3] = false) ∧
    (let rulesPreempt : List BPERule := [⟨1, 2, 4⟩, ⟨0, 1, 3⟩, ⟨2, 5, 6⟩]
     bpeEncode rulesPreempt [0, 1] = [3] ∧
     bpeEncode rulesPreempt [2, 5] = [6] ∧
     ¬ SeamMergeable rulesPreempt [3] [6] ∧
     bpeEncode rulesPreempt ([0, 1] ++ [2, 5]) = [0, 4, 5] ∧
     bpeEncode rulesPreempt ([0, 1] ++ [2, 5]) ≠ bpeEncode rulesPreempt [0, 1] ++ bpeEncode rulesPreempt [2, 5] ∧
     NoCrossSeamAlongTrace rulesPreempt [0, 1] [2, 5] = false) ∧
    (let ruleAA : List BPERule := [⟨0, 0, 1⟩]
     (∀ k : Nat,
       bpeEncode ruleAA (List.replicate (2 * k) 0) = List.replicate k 1 ∧
       bpeEncode ruleAA (0 :: List.replicate (2 * k) 0) = List.replicate k 1 ++ [0]) ∧
     (∀ k : Nat, 1 ≤ k →
       bpeEncode ruleAA (0 :: List.replicate (2 * k) 0) ≠
         0 :: bpeEncode ruleAA (List.replicate (2 * k) 0))) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro rules tokLen hpos hadd raw_u raw_v
    exact bpeEncode_append_iff_traceAux rules tokLen hpos hadd
      (raw_u.length + raw_v.length) raw_u raw_v (raw_u.length + raw_v.length + 1)
      (Nat.le_refl _) (by omega)
  · intro rules u v hu hv
    have hu' := (firstApplicableRule_none_iff rules u).mp hu
    have hv' := (firstApplicableRule_none_iff rules v).mp hv
    constructor
    · intro hfix hseam
      unfold SeamMergeable at hseam
      cases hlast : u.getLast? <;> cases hhead : v.head?
      · simp [hlast, hhead] at hseam
      · simp [hlast, hhead] at hseam
      · simp [hlast, hhead] at hseam
      · rename_i a b
        simp only [hlast, hhead] at hseam
        rcases hseam with ⟨r0, hr0_mem, hr0_l, hr0_r⟩
        have hlen_pos : 1 ≤ (u ++ v).length := by
          cases hu_eq : u with
          | nil => simp [hu_eq] at hlast
          | cons _ _ => simp
        have hpair0 : hasAdjacentPair r0.lhs r0.rhs (u ++ v) = true := by
          rw [hasAdjacentPair_append]
          have hsm : seamMatch r0.lhs r0.rhs u v = true := by
            simp [seamMatch, hlast, hhead, hr0_l, hr0_r]
          simp [hsm]
        have hnotnone : firstApplicableRule rules (u ++ v) ≠ none := by
          intro hnone
          have hf := (firstApplicableRule_none_iff rules (u ++ v)).mp hnone r0 hr0_mem
          rw [hpair0] at hf
          exact Bool.false_ne_true hf.symm
        cases hfar : firstApplicableRule rules (u ++ v) with
        | none => exact absurd hfar hnotnone
        | some r =>
            have ⟨_, hpr⟩ := firstApplicableRule_some_mem rules (u ++ v) r hfar
            have hlt_step : (applyRuleGreedy r (u ++ v)).length < (u ++ v).length :=
              applyRuleGreedy_length_lt r (u ++ v) hpr
            have hlt_enc : (bpeEncode rules (u ++ v)).length < (u ++ v).length := by
              unfold bpeEncode
              cases hlen : (u ++ v).length with
              | zero => omega
              | succ f =>
                  simp only [bpeEncodeAux, hfar]
                  have hle := bpeEncodeAux_length_le rules f (applyRuleGreedy r (u ++ v))
                  omega
            rw [hfix] at hlt_enc
            omega
    · intro hnoseam
      have hnone : firstApplicableRule rules (u ++ v) = none := by
        rw [firstApplicableRule_none_iff]
        intro r hr
        rw [hasAdjacentPair_append, hu' r hr, hv' r hr]
        simp only [Bool.false_or]
        unfold seamMatch
        cases hlast : u.getLast? <;> cases hhead : v.head?
        · rfl
        · rfl
        · rfl
        · rename_i a b
          cases htrue : (a == r.lhs && b == r.rhs)
          · simp [htrue]
          · exfalso
            have heq : a = r.lhs ∧ b = r.rhs := by
              simp only [Bool.and_eq_true, beq_iff_eq] at htrue
              exact htrue
            apply hnoseam
            unfold SeamMergeable
            simp only [hlast, hhead]
            exact ⟨r, hr, heq.1.symm, heq.2.symm⟩
      exact bpeEncodeAux_none_fixed rules (u ++ v) hnone (u ++ v).length
  · dsimp only
    refine ⟨by decide, by decide, ?_, by decide, by decide, by decide⟩
    unfold SeamMergeable
    simp
  · dsimp only
    refine ⟨by decide, by decide, ?_, by decide, by decide, by decide⟩
    unfold SeamMergeable
    simp
  · dsimp only
    have hclosed : ∀ k : Nat,
        bpeEncode [⟨0, 0, 1⟩] (List.replicate (2 * k) 0) = List.replicate k 1 ∧
        bpeEncode [⟨0, 0, 1⟩] (0 :: List.replicate (2 * k) 0) = List.replicate k 1 ++ [0] := by
      intro k
      constructor
      · cases k with
        | zero => rfl
        | succ k' =>
            unfold bpeEncode
            have hlen : (List.replicate (2 * (k' + 1)) 0).length = (2 * k' + 1) + 1 := by
              simp; omega
            rw [hlen]
            have hstep : ∀ (f : Nat) (w : List Nat),
                bpeEncodeAux [⟨0, 0, 1⟩] (f + 1) w =
                  match firstApplicableRule [⟨0, 0, 1⟩] w with
                  | none => w
                  | some r => bpeEncodeAux [⟨0, 0, 1⟩] f (applyRuleGreedy r w) := fun _ _ => rfl
            rw [hstep]
            have hpair : hasAdjacentPair 0 0 (List.replicate (2 * (k' + 1)) 0) = true := by
              have hrep : List.replicate (2 * (k' + 1)) 0 = 0 :: 0 :: List.replicate (2 * k') 0 := by
                have : 2 * (k' + 1) = (2 * k') + 1 + 1 := by omega
                rw [this, List.replicate_succ, List.replicate_succ]
              rw [hrep]; simp [hasAdjacentPair]
            simp only [firstApplicableRule, hpair, ↓reduceIte]
            rw [applyRuleGreedy_aa_even (k' + 1)]
            exact bpeEncodeAux_none_fixed [⟨0, 0, 1⟩] (List.replicate (k' + 1) 1)
              (by simp [firstApplicableRule, hasAdj00_rep1]) _
      · cases k with
        | zero => decide
        | succ k' =>
            unfold bpeEncode
            have hlen : (0 :: List.replicate (2 * (k' + 1)) 0).length = (2 * k' + 2) + 1 := by
              simp; omega
            rw [hlen]
            have hstep : ∀ (f : Nat) (w : List Nat),
                bpeEncodeAux [⟨0, 0, 1⟩] (f + 1) w =
                  match firstApplicableRule [⟨0, 0, 1⟩] w with
                  | none => w
                  | some r => bpeEncodeAux [⟨0, 0, 1⟩] f (applyRuleGreedy r w) := fun _ _ => rfl
            rw [hstep]
            have hpair : hasAdjacentPair 0 0 (0 :: List.replicate (2 * (k' + 1)) 0) = true := by
              have hrep : List.replicate (2 * (k' + 1)) 0 = 0 :: 0 :: List.replicate (2 * k') 0 := by
                have : 2 * (k' + 1) = (2 * k') + 1 + 1 := by omega
                rw [this, List.replicate_succ, List.replicate_succ]
              rw [hrep]; simp [hasAdjacentPair]
            simp only [firstApplicableRule, hpair, ↓reduceIte]
            rw [applyRuleGreedy_aa_odd (k' + 1)]
            exact bpeEncodeAux_none_fixed [⟨0, 0, 1⟩] (List.replicate (k' + 1) 1 ++ [0])
              (by simp [firstApplicableRule, hasAdj00_rep1_snoc0]) _
    refine ⟨hclosed, ?_⟩
    intro k hk
    cases k with
    | zero => omega
    | succ k' =>
        rw [(hclosed (k' + 1)).1, (hclosed (k' + 1)).2, List.replicate_succ, List.cons_append]
        intro hbad
        have h01 : (1 : Nat) = 0 := List.cons.inj hbad |>.1
        omega

theorem thm_u8_3_early_exit_dag_invariance_and_neg_control :
    (∀ {Val : Type} (net : EarlyExitNet Val) (P : Nat) (dummy : Nat → Nat → Val),
      (∀ ℓ t : Nat, ℓ ≤ net.L_s →
        evalEarlyExitSkip net P dummy ℓ t = evalEarlyExitFull net ℓ t) ∧
      (∀ ℓ t : Nat, P ≤ t + 1 →
        evalEarlyExitSkip net P dummy ℓ t = evalEarlyExitFull net ℓ t)) ∧
    (let x : Nat → Nat := fun t => if t = 0 then 1 else 0
     evalRecFull x 1 = 1 ∧ evalRecSkip x 2 1 = 0 ∧ evalRecSkip x 2 1 ≠ evalRecFull x 1) := by
  refine ⟨?_, by decide⟩
  intro Val net P dummy
  have hlower : ∀ ℓ : Nat, ℓ ≤ net.L_s → ∀ t : Nat,
      evalEarlyExitSkip net P dummy ℓ t = evalEarlyExitFull net ℓ t := by
    intro ℓ
    induction ℓ using Nat.strongRecOn with
    | ind ℓ ih =>
        intro hle t
        cases ℓ with
        | zero => simp [evalEarlyExitSkip, evalEarlyExitFull]
        | succ ℓ' =>
            have hlt : ℓ' < net.L_s := by omega
            simp only [evalEarlyExitSkip, evalEarlyExitFull, hlt, ↓reduceDIte]
            congr 1
            funext k τ
            exact ih k.val k.isLt (by omega) τ.val
  refine ⟨fun ℓ t hle => hlower ℓ hle t, ?_⟩
  intro ℓ
  induction ℓ using Nat.strongRecOn with
  | ind ℓ ih =>
      intro t ht
      cases ℓ with
      | zero => simp [evalEarlyExitSkip, evalEarlyExitFull]
      | succ ℓ' =>
          by_cases hlt : ℓ' < net.L_s
          · exact hlower (ℓ' + 1) (by omega) t
          · have hnotprefix : ¬ (t + 1 < P) := by omega
            simp only [evalEarlyExitSkip, evalEarlyExitFull, hlt, ↓reduceDIte, hnotprefix, ↓reduceIte]
            have hkv : (fun (ℓ'' : Fin (net.L_s + 1)) (τ : Fin (t + 1)) =>
                evalEarlyExitSkip net P dummy ℓ''.val τ.val) =
                (fun (ℓ'' : Fin (net.L_s + 1)) (τ : Fin (t + 1)) =>
                evalEarlyExitFull net ℓ''.val τ.val) := by
              funext ℓ'' τ
              exact hlower ℓ''.val (by omega) τ.val
            rw [hkv, ih ℓ' (by omega) t ht]

theorem thm_u8_3_multihop_xor_1plus1_obstruction :
    IsProbDist xorUniformDist ∧
    (∀ q : Fin 2 → Rat, xorRisk1 q = (1 : Rat) / 2 ∧ xorRisk2 q = (1 : Rat) / 2) ∧
    (∀ f : Fin 2 → Bool,
      probEvent xorUniformDist (fun ω => f (xorX1 ω) != xorTarget ω) = (1 : Rat) / 2 ∧
      probEvent xorUniformDist (fun ω => f (xorX2 ω) != xorTarget ω) = (1 : Rat) / 2) ∧
    probEvent xorUniformDist (fun ω =>
      ((xorX1 ω).val != (xorX2 ω).val) != xorTarget ω) = 0 := by
  refine ⟨⟨?_, ?_⟩, ?_, ?_, ?_⟩
  · intro i; unfold xorUniformDist; grind
  · simp only [sumFin, xorUniformDist]; grind
  · intro q
    have h00 : xorX1 (0 : Fin 4) = ⟨0, by decide⟩ := rfl
    have h01 : xorX1 ((0 : Fin 3).succ) = ⟨0, by decide⟩ := rfl
    have h02 : xorX1 (((0 : Fin 2).succ).succ) = ⟨1, by decide⟩ := rfl
    have h03 : xorX1 ((((0 : Fin 1).succ).succ).succ) = ⟨1, by decide⟩ := rfl
    have h10 : xorX2 (0 : Fin 4) = ⟨0, by decide⟩ := rfl
    have h11 : xorX2 ((0 : Fin 3).succ) = ⟨1, by decide⟩ := rfl
    have h12 : xorX2 (((0 : Fin 2).succ).succ) = ⟨0, by decide⟩ := rfl
    have h13 : xorX2 ((((0 : Fin 1).succ).succ).succ) = ⟨1, by decide⟩ := rfl
    have ht0 : xorTarget (0 : Fin 4) = false := rfl
    have ht1 : xorTarget ((0 : Fin 3).succ) = true := rfl
    have ht2 : xorTarget (((0 : Fin 2).succ).succ) = true := rfl
    have ht3 : xorTarget ((((0 : Fin 1).succ).succ).succ) = false := rfl
    constructor
    · simp only [xorRisk1, expect, xorUniformDist, sumFin, h00, h01, h02, h03, ht0, ht1, ht2, ht3]
      simp only [Bool.false_eq_true, ↓reduceIte]
      grind
    · simp only [xorRisk2, expect, xorUniformDist, sumFin, h10, h11, h12, h13, ht0, ht1, ht2, ht3]
      simp only [Bool.false_eq_true, ↓reduceIte]
      grind
  · intro f
    have h00 : xorX1 (0 : Fin 4) = ⟨0, by decide⟩ := rfl
    have h01 : xorX1 ((0 : Fin 3).succ) = ⟨0, by decide⟩ := rfl
    have h02 : xorX1 (((0 : Fin 2).succ).succ) = ⟨1, by decide⟩ := rfl
    have h03 : xorX1 ((((0 : Fin 1).succ).succ).succ) = ⟨1, by decide⟩ := rfl
    have h10 : xorX2 (0 : Fin 4) = ⟨0, by decide⟩ := rfl
    have h11 : xorX2 ((0 : Fin 3).succ) = ⟨1, by decide⟩ := rfl
    have h12 : xorX2 (((0 : Fin 2).succ).succ) = ⟨0, by decide⟩ := rfl
    have h13 : xorX2 ((((0 : Fin 1).succ).succ).succ) = ⟨1, by decide⟩ := rfl
    have ht0 : xorTarget (0 : Fin 4) = false := rfl
    have ht1 : xorTarget ((0 : Fin 3).succ) = true := rfl
    have ht2 : xorTarget (((0 : Fin 2).succ).succ) = true := rfl
    have ht3 : xorTarget ((((0 : Fin 1).succ).succ).succ) = false := rfl
    constructor
    · simp only [probEvent, xorUniformDist, sumFin, h00, h01, h02, h03, ht0, ht1, ht2, ht3]
      cases f ⟨0, by decide⟩ <;> cases f ⟨1, by decide⟩ <;> simp <;> grind
    · simp only [probEvent, xorUniformDist, sumFin, h10, h11, h12, h13, ht0, ht1, ht2, ht3]
      cases f ⟨0, by decide⟩ <;> cases f ⟨1, by decide⟩ <;> simp <;> grind
  · simp only [probEvent, xorUniformDist, xorTarget, xorX1, xorX2, sumFin]; simp; grind

theorem thm_s0_swa_modulo_scatter_collision (pos l_q swa_cap : Nat) (hcap : 0 < swa_cap) :
    ((∃ i j : Fin l_q, i ≠ j ∧
        scatterSlot pos swa_cap hcap i = scatterSlot pos swa_cap hcap j) ↔
      swa_cap < l_q) ∧
    (∀ i j : Fin (Nat.min l_q swa_cap),
      scatterSlot pos swa_cap hcap i = scatterSlot pos swa_cap hcap j → i = j) := by
  have hinj : ∀ {m : Nat}, m ≤ swa_cap → ∀ i j : Fin m,
      scatterSlot pos swa_cap hcap i = scatterSlot pos swa_cap hcap j → i = j := by
    intro m hm i j heq
    have hmod : (pos + i.val) % swa_cap = (pos + j.val) % swa_cap := by
      simpa [scatterSlot] using congrArg Fin.val heq
    have hi : i.val < swa_cap := by omega
    have hj : j.val < swa_cap := by omega
    have hdiv_i := Nat.div_add_mod (pos + i.val) swa_cap
    have hdiv_j := Nat.div_add_mod (pos + j.val) swa_cap
    have hq_eq : (pos + i.val) / swa_cap = (pos + j.val) / swa_cap := by
      by_cases heqq : (pos + i.val) / swa_cap = (pos + j.val) / swa_cap
      · exact heqq
      · exfalso
        rcases Nat.lt_or_gt_of_ne heqq with hlt | hgt
        · have : swa_cap * ((pos + i.val) / swa_cap) + swa_cap ≤ swa_cap * ((pos + j.val) / swa_cap) := by
            have := Nat.mul_le_mul_left swa_cap (Nat.succ_le_of_lt hlt)
            simpa [Nat.mul_succ] using this
          omega
        · have : swa_cap * ((pos + j.val) / swa_cap) + swa_cap ≤ swa_cap * ((pos + i.val) / swa_cap) := by
            have := Nat.mul_le_mul_left swa_cap (Nat.succ_le_of_lt hgt)
            simpa [Nat.mul_succ] using this
          omega
    rw [hq_eq] at hdiv_i
    apply Fin.ext
    omega
  refine ⟨?_, hinj (Nat.min_le_right l_q swa_cap)⟩
  constructor
  · rintro ⟨i, j, hne, heq⟩
    by_cases hlt : swa_cap < l_q
    · exact hlt
    · exact absurd (hinj (by omega) i j heq) hne
  · intro hlt
    refine ⟨⟨0, by omega⟩, ⟨swa_cap, hlt⟩, ?_, ?_⟩
    · intro h; have hv := congrArg Fin.val h; simp at hv; omega
    · apply Fin.ext
      simp only [scatterSlot, Nat.add_zero, Nat.add_mod_right]

/-! ### Group 4: `U4.1(3)` — Division-Free Branching `Tree-WY` DAG & `ReplaySSM` Compression -/

private theorem treeGamma_none {N : Nat} (par : Fin N → Option (Fin N)) (htopo : IsTopoTree par)
    (g : Fin N → Rat) (u a : Fin N) (hpar : par u = none) :
    treeGamma par htopo g u a = 0 := by
  rw [treeGamma]
  split
  · rfl
  · rename_i p hp; rw [hpar] at hp; cases hp

private theorem treeGamma_some {N : Nat} (par : Fin N → Option (Fin N)) (htopo : IsTopoTree par)
    (g : Fin N → Rat) (u p a : Fin N) (hpar : par u = some p) :
    treeGamma par htopo g u a = if a = p then g u else g u * treeGamma par htopo g p a := by
  rw [treeGamma]
  split
  · rename_i hn; rw [hpar] at hn; cases hn
  · rename_i p' hp'
    rw [hpar] at hp'
    injection hp' with hpp
    subst hpp
    rfl

private theorem treeGamma_eq_zero_of_ge {N : Nat} (par : Fin N → Option (Fin N)) (htopo : IsTopoTree par)
    (g : Fin N → Rat) : ∀ (u a : Fin N), u.val ≤ a.val → treeGamma par htopo g u a = 0 := by
  intro u
  induction hval : u.val using Nat.strongRecOn generalizing u with
  | ind n ih =>
      intro a hle
      cases hpar : par u with
      | none => exact treeGamma_none par htopo g u a hpar
      | some p =>
          rw [treeGamma_some par htopo g u p a hpar]
          have hp : p.val < u.val := htopo u p hpar
          have hne : a ≠ p := by intro heq; subst heq; omega
          simp only [hne, ↓reduceIte]
          have hz := ih p.val (by omega) p rfl a (by omega)
          rw [hz]; grind

private theorem sumFin_eq_diag_add_lt {N : Nat} (f : Fin N → Rat) (u : Fin N)
    (hupper : ∀ a : Fin N, u.val < a.val → f a = 0) :
    sumFin f = f u + sumFin (fun a : Fin N => if a.val < u.val then f a else 0) := by
  have hsplit : sumFin f = sumFin (fun a : Fin N =>
      (if a = u then f u else 0) + (if a.val < u.val then f a else 0)) := by
    apply sumFin_congr
    intro a
    by_cases heq : a = u
    · subst heq
      have hnotlt : ¬ (a.val < a.val) := Nat.lt_irrefl _
      simp only [↓reduceIte, hnotlt]; grind
    · by_cases hlt : a.val < u.val
      · simp only [heq, hlt, ↓reduceIte]; grind
      · have hgt : u.val < a.val := by
          have : a.val ≠ u.val := fun hv => heq (Fin.ext hv)
          omega
        simp only [heq, hlt, ↓reduceIte, hupper a hgt]; grind
  rw [hsplit, sumFin_add, sumFin_single u (f u)]

private theorem treeWYT_unfold {N d_k : Nat}
    (par : Fin N → Option (Fin N)) (htopo : IsTopoTree par)
    (g β : Fin N → Rat) (k : Fin N → Fin d_k → Rat) (u c : Fin N) :
    treeWYT par htopo g β k u c =
      (if c = u then β u else 0) -
        sumFin (fun a : Fin N =>
          if a.val < u.val then
            treeWYM par htopo g β k u a * treeWYT par htopo g β k a c
          else 0) := by
  rw [treeWYT]
  congr 1

private theorem seqGDNState_none {N d_k d_v : Nat}
    (par : Fin N → Option (Fin N)) (htopo : IsTopoTree par)
    (g β : Fin N → Rat) (k : Fin N → Fin d_k → Rat) (v : Fin N → Fin d_v → Rat)
    (u : Fin N) (hpar : par u = none) (i : Fin d_v) (j : Fin d_k) :
    seqGDNState par htopo g β k v u i j = β u * v u i * k u j := by
  suffices hfn : seqGDNState par htopo g β k v u = fun i j => β u * v u i * k u j by
    rw [hfn]
  rw [seqGDNState]
  split
  · rfl
  · rename_i p hp; rw [hpar] at hp; cases hp

private theorem seqGDNState_some {N d_k d_v : Nat}
    (par : Fin N → Option (Fin N)) (htopo : IsTopoTree par)
    (g β : Fin N → Rat) (k : Fin N → Fin d_k → Rat) (v : Fin N → Fin d_v → Rat)
    (u p : Fin N) (hpar : par u = some p) (i : Fin d_v) (j : Fin d_k) :
    seqGDNState par htopo g β k v u i j =
      g u * seqGDNState par htopo g β k v p i j +
        β u * (v u i - g u * dot (seqGDNState par htopo g β k v p i) (k u)) * k u j := by
  suffices hfn : seqGDNState par htopo g β k v u =
      fun i j =>
        g u * seqGDNState par htopo g β k v p i j +
          β u * (v u i - g u * dot (seqGDNState par htopo g β k v p i) (k u)) * k u j by
    rw [hfn]
  rw [seqGDNState]
  split
  · rename_i hn; rw [hpar] at hn; cases hn
  · rename_i p' hp'
    rw [hpar] at hp'
    injection hp' with hpp
    subst hpp
    rfl

private theorem treeWYW_recurrence {N d_k d_v : Nat}
    (par : Fin N → Option (Fin N)) (htopo : IsTopoTree par)
    (g β : Fin N → Rat) (k : Fin N → Fin d_k → Rat) (v : Fin N → Fin d_v → Rat)
    (u : Fin N) (i : Fin d_v) :
    treeWYW par htopo g β k v u i =
      β u * v u i -
        sumFin (fun a : Fin N =>
          if a.val < u.val then
            treeWYM par htopo g β k u a * treeWYW par htopo g β k v a i
          else 0) := by
  unfold treeWYW
  have h1 : sumFin (fun c : Fin N => treeWYT par htopo g β k u c * v c i) =
      sumFin (fun c : Fin N =>
        (if c = u then β u * v c i else 0) -
        sumFin (fun a : Fin N =>
          (if a.val < u.val then treeWYM par htopo g β k u a * treeWYT par htopo g β k a c else 0) * v c i)) := by
    apply sumFin_congr
    intro c
    rw [treeWYT_unfold, sumFin_mul_right]
    by_cases hcu : c = u
    · simp only [hcu, ↓reduceIte]; grind
    · simp only [hcu, ↓reduceIte]; grind
  rw [h1, sumFin_sub]
  have hdiag : sumFin (fun c : Fin N => if c = u then β u * v c i else 0) = β u * v u i := by
    have hc : sumFin (fun c : Fin N => if c = u then β u * v c i else 0) =
        sumFin (fun c : Fin N => if c = u then β u * v u i else 0) :=
      sumFin_congr (fun c => by by_cases h : c = u <;> simp [h])
    rw [hc, sumFin_single]
  rw [hdiag, sumFin_swap]
  congr 1
  apply sumFin_congr
  intro a
  by_cases hlt : a.val < u.val
  · simp only [hlt, ↓reduceIte]
    have h2 : sumFin (fun c : Fin N =>
        treeWYM par htopo g β k u a * treeWYT par htopo g β k a c * v c i) =
        sumFin (fun c : Fin N =>
        treeWYM par htopo g β k u a * (treeWYT par htopo g β k a c * v c i)) :=
      sumFin_congr (fun c => by grind)
    rw [h2, sumFin_mul_left]
  · simp only [hlt, ↓reduceIte]
    have h0 : sumFin (fun c : Fin N => (0 : Rat) * v c i) = sumFin (fun _ : Fin N => (0 : Rat)) :=
      sumFin_congr (fun c => by grind)
    rw [h0, sumFin_const_zero]

theorem thm_u4_1_tree_wy_division_free_equivalence {N d_k d_v : Nat}
    (par : Fin N → Option (Fin N)) (htopo : IsTopoTree par)
    (g β : Fin N → Rat) (k : Fin N → Fin d_k → Rat) (v : Fin N → Fin d_v → Rat) :
    (∀ u : Fin N, treeWYM par htopo g β k u u = 1) ∧
    (∀ u a : Fin N, u.val < a.val → treeWYM par htopo g β k u a = 0) ∧
    treeWYDiagProd par htopo g β k = 1 ∧
    (∀ u c : Fin N,
      sumFin (fun a : Fin N => treeWYM par htopo g β k u a * treeWYT par htopo g β k a c) =
        if u = c then β u else 0) ∧
    (∀ (u : Fin N) (i : Fin d_v) (j : Fin d_k),
      treeWYState par htopo g β k v u i j = seqGDNState par htopo g β k v u i j) ∧
    (∀ (u : Fin N), g u = 0 → ∀ (i : Fin d_v) (j : Fin d_k),
      treeWYState par htopo g β k v u i j = β u * v u i * k u j) ∧
    (∀ (u : Fin N), β u = 1 → normSq (k u) = 1 → ∀ (j : Fin d_k),
      k u j - β u * dot (k u) (k u) * k u j = 0) := by
  have hdiag : ∀ u : Fin N, treeWYM par htopo g β k u u = 1 := by
    intro u; simp [treeWYM]
  have hupper : ∀ u a : Fin N, u.val < a.val → treeWYM par htopo g β k u a = 0 := by
    intro u a hlt
    unfold treeWYM
    have hne : a ≠ u := by intro h; subst h; omega
    simp only [hne, ↓reduceIte, treeGamma_eq_zero_of_ge par htopo g u a (by omega)]
    grind
  have hdet : treeWYDiagProd par htopo g β k = 1 := by
    unfold treeWYDiagProd
    rw [prodFin_congr (g := fun _ => (1 : Rat)) hdiag, prodFin_const_one]
  have hMT : ∀ u c : Fin N,
      sumFin (fun a : Fin N => treeWYM par htopo g β k u a * treeWYT par htopo g β k a c) =
        if u = c then β u else 0 := by
    intro u c
    rw [sumFin_eq_diag_add_lt _ u (fun a hlt => by rw [hupper u a hlt]; grind)]
    rw [hdiag u, Rat.one_mul, treeWYT_unfold]
    by_cases huc : u = c
    · subst huc
      simp only [↓reduceIte]; grind
    · have hcu : c ≠ u := fun h => huc h.symm
      simp only [huc, hcu, ↓reduceIte]; grind
  have heq_state : ∀ (u : Fin N) (i : Fin d_v) (j : Fin d_k),
      treeWYState par htopo g β k v u i j = seqGDNState par htopo g β k v u i j := by
    intro u
    induction hval : u.val using Nat.strongRecOn generalizing u with
    | ind n ih =>
        intro i j
        unfold treeWYState
        cases hpar : par u with
        | none =>
            rw [seqGDNState_none par htopo g β k v u hpar i j]
            have hgam : ∀ a : Fin N, treeGamma par htopo g u a = 0 :=
              fun a => treeGamma_none par htopo g u a hpar
            have hW : treeWYW par htopo g β k v u i = β u * v u i := by
              rw [treeWYW_recurrence]
              have hz : sumFin (fun a : Fin N =>
                  if a.val < u.val then
                    treeWYM par htopo g β k u a * treeWYW par htopo g β k v a i
                  else 0) = 0 := by
                rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun a => by
                  by_cases hlt : a.val < u.val
                  · have hne : a ≠ u := by intro h; subst h; omega
                    simp only [hlt, ↓reduceIte, treeWYM, hne, hgam a]; grind
                  · simp only [hlt, ↓reduceIte])]
                exact sumFin_const_zero
              rw [hz]; grind
            have hsum0 : sumFin (fun a : Fin N =>
                treeGamma par htopo g u a * treeWYW par htopo g β k v a i * k a j) = 0 := by
              rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun a => by rw [hgam a]; grind)]
              exact sumFin_const_zero
            rw [hW, hsum0]; grind
        | some p =>
            rw [seqGDNState_some par htopo g β k v u p hpar i j]
            have hp_lt : p.val < u.val := htopo u p hpar
            have ihp : ∀ j' : Fin d_k,
                treeWYState par htopo g β k v p i j' = seqGDNState par htopo g β k v p i j' :=
              fun j' => ih p.val (by omega) p rfl i j'
            have hscale_Sp : ∀ j' : Fin d_k,
                g u * seqGDNState par htopo g β k v p i j' =
                  sumFin (fun a : Fin N =>
                    treeGamma par htopo g u a * treeWYW par htopo g β k v a i * k a j') := by
              intro j'
              rw [← ihp j']
              unfold treeWYState
              rw [Rat.mul_add, ← sumFin_mul_left]
              have hsplit : sumFin (fun a : Fin N =>
                  treeGamma par htopo g u a * treeWYW par htopo g β k v a i * k a j') =
                  sumFin (fun a : Fin N =>
                    (if a = p then g u * (treeWYW par htopo g β k v p i * k p j') else 0) +
                    g u * (treeGamma par htopo g p a * treeWYW par htopo g β k v a i * k a j')) := by
                apply sumFin_congr
                intro a
                rw [treeGamma_some par htopo g u p a hpar]
                by_cases hap : a = p
                · subst hap
                  have hz : treeGamma par htopo g a a = 0 :=
                    treeGamma_eq_zero_of_ge par htopo g a a (Nat.le_refl _)
                  simp only [↓reduceIte, hz]; grind
                · simp only [hap, ↓reduceIte]; grind
              rw [hsplit, sumFin_add, sumFin_single]
            have hdot_Sp :
                g u * dot (seqGDNState par htopo g β k v p i) (k u) =
                  sumFin (fun a : Fin N =>
                    treeGamma par htopo g u a * dot (k a) (k u) * treeWYW par htopo g β k v a i) := by
              unfold dot
              rw [← sumFin_mul_left]
              have h1 : sumFin (fun j' : Fin d_k => g u * (seqGDNState par htopo g β k v p i j' * k u j')) =
                  sumFin (fun j' : Fin d_k =>
                    sumFin (fun a : Fin N =>
                      treeGamma par htopo g u a * treeWYW par htopo g β k v a i * k a j' * k u j')) := by
                apply sumFin_congr
                intro j'
                have hs := hscale_Sp j'
                rw [sumFin_mul_right, ← hs]
                grind
              rw [h1, sumFin_swap]
              apply sumFin_congr
              intro a
              have h2 : sumFin (fun j' : Fin d_k =>
                  treeGamma par htopo g u a * treeWYW par htopo g β k v a i * k a j' * k u j') =
                  sumFin (fun j' : Fin d_k =>
                    (treeGamma par htopo g u a * treeWYW par htopo g β k v a i) * (k a j' * k u j')) :=
                sumFin_congr (fun j' => by grind)
              rw [h2, sumFin_mul_left]
              grind
            have hW_eq : treeWYW par htopo g β k v u i =
                β u * (v u i - g u * dot (seqGDNState par htopo g β k v p i) (k u)) := by
              rw [treeWYW_recurrence, hdot_Sp]
              have hsum_eq : sumFin (fun a : Fin N =>
                  if a.val < u.val then
                    treeWYM par htopo g β k u a * treeWYW par htopo g β k v a i
                  else 0) =
                  β u * sumFin (fun a : Fin N =>
                    treeGamma par htopo g u a * dot (k a) (k u) * treeWYW par htopo g β k v a i) := by
                rw [← sumFin_mul_left]
                apply sumFin_congr
                intro a
                by_cases hlt : a.val < u.val
                · have hne : a ≠ u := by intro h; subst h; omega
                  simp only [hlt, ↓reduceIte, treeWYM, hne]; grind
                · have hz := treeGamma_eq_zero_of_ge par htopo g u a (by omega)
                  simp only [hlt, ↓reduceIte, hz]; grind
              rw [hsum_eq]; grind
            rw [hW_eq, ← hscale_Sp j]
            grind
  refine ⟨hdiag, hupper, hdet, hMT, heq_state, ?_, ?_⟩
  · intro u hgu i j
    rw [heq_state u i j]
    cases hpar : par u with
    | none => exact seqGDNState_none par htopo g β k v u hpar i j
    | some p =>
        rw [seqGDNState_some par htopo g β k v u p hpar i j, hgu]
        grind
  · intro u hβ hnorm j
    unfold normSq at hnorm
    rw [hβ, hnorm]; grind

theorem thm_u4_1_replay_ssm_compression_iff (d_k d_v W : Nat)
    (hd : d_k + d_v + 2 < d_k * d_v) (hW : 1 ≤ W) :
    ((d_k * d_v + W * (d_k + d_v + 2) : Nat) : Rat) < ((W * (d_k * d_v) : Nat) : Rat) ↔
      1 + ((d_k + d_v + 2 : Nat) : Rat) / ((d_k * d_v - (d_k + d_v + 2) : Nat) : Rat) <
        (W : Rat) := by
  have _ := hW
  let D : Nat := d_k * d_v - (d_k + d_v + 2)
  have hD_pos : (0 : Rat) < (D : Rat) := rat_natCast_pos (by omega)
  have hD_cast : (D : Rat) = ((d_k * d_v : Nat) : Rat) - ((d_k + d_v + 2 : Nat) : Rat) := by
    have hadd : D + (d_k + d_v + 2) = d_k * d_v := Nat.sub_add_cancel (by omega)
    have hadd' : (D : Rat) + ((d_k + d_v + 2 : Nat) : Rat) = ((d_k * d_v : Nat) : Rat) := by
      rw [← Rat.natCast_add, hadd]
    grind
  have h1 : 1 + ((d_k + d_v + 2 : Nat) : Rat) / (D : Rat) < (W : Rat) ↔
      ((d_k + d_v + 2 : Nat) : Rat) / (D : Rat) < (W : Rat) - 1 := by
    constructor <;> intro h <;> grind
  rw [h1, rat_div_lt_iff hD_pos, hD_cast]
  have hL : ((d_k * d_v + W * (d_k + d_v + 2) : Nat) : Rat) =
      ((d_k * d_v : Nat) : Rat) + (W : Rat) * ((d_k + d_v + 2 : Nat) : Rat) := by
    grind
  have hR : ((W * (d_k * d_v) : Nat) : Rat) = (W : Rat) * ((d_k * d_v : Nat) : Rat) := by
    grind
  rw [hL, hR]
  constructor <;> intro h <;> grind
