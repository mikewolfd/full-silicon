import Wave3GapsPureDefs

/-!
# Wave3GapsPureProofs

Machine-checked Pure-`Init` Lean 4.36 proofs (ZERO Mathlib, ZERO `sorry`, ZERO `admit`,
ZERO `native_decide`, ZERO `Lean.ofReduceBool`) discharging all 32 frozen theorem signatures in
`Wave3GapsPureSpec.lean` across Groups 1–11 (`fs-7pa9`).
-/

open Wave3GapsPure

/-! ## Private Shared Pure-`Init` Helpers -/

private theorem rabs_nonneg (x : Rat) : 0 ≤ rabs x := by
  unfold rabs; split <;> grind

private theorem rabs_neg (x : Rat) : rabs (-x) = rabs x := by
  unfold rabs; split <;> split <;> grind

private theorem rabs_sq (x : Rat) : rabs x * rabs x = x * x := by
  unfold rabs; split <;> grind

private theorem rabs_mul (x y : Rat) : rabs (x * y) = rabs x * rabs y := by
  unfold rabs
  by_cases hx : 0 ≤ x <;> by_cases hy : 0 ≤ y
  · have hxy : 0 ≤ x * y := Rat.mul_nonneg hx hy
    simp [hx, hy, hxy]
  · have hy' : 0 ≤ -y := by grind
    have hxy' : 0 ≤ x * (-y) := Rat.mul_nonneg hx hy'
    by_cases hxy : 0 ≤ x * y
    · have h0 : x * y = 0 := by grind
      simp [hx, hy, hxy]; grind
    · simp [hx, hy, hxy]; grind
  · have hx' : 0 ≤ -x := by grind
    have hxy' : 0 ≤ (-x) * y := Rat.mul_nonneg hx' hy
    by_cases hxy : 0 ≤ x * y
    · have h0 : x * y = 0 := by grind
      simp [hx, hy, hxy]; grind
    · simp [hx, hy, hxy]; grind
  · have hx' : 0 ≤ -x := by grind
    have hy' : 0 ≤ -y := by grind
    have hxy : 0 ≤ x * y := by
      have h := Rat.mul_nonneg hx' hy'
      grind
    simp [hx, hy, hxy]; grind

private theorem sq_nonneg (x : Rat) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Rat.mul_nonneg h h
  · have h' : 0 ≤ -x := by grind
    have hm := Rat.mul_nonneg h' h'
    grind

private theorem sq_pos_of_ne_zero {x : Rat} (hx : x ≠ 0) : 0 < x * x := by
  by_cases h : 0 < x
  · exact Rat.mul_pos h h
  · have h' : 0 < -x := by grind
    have hm := Rat.mul_pos h' h'
    grind

private theorem rat_mul_div_cancel {a b : Rat} (ha : a ≠ 0) : a * (b / a) = b := by
  rw [Rat.mul_comm, Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel a ha, Rat.mul_one]

private theorem rat_div_mul_cancel {a b : Rat} (ha : a ≠ 0) : (b / a) * a = b := by
  rw [Rat.mul_comm]; exact rat_mul_div_cancel ha

private theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  have hinv : 0 < b⁻¹ := by
    by_cases h : 0 < b⁻¹
    · exact h
    · have hle : b⁻¹ ≤ 0 := by grind
      have hm : b * b⁻¹ ≤ 0 := by
        have h' : 0 ≤ b * (-b⁻¹) := Rat.mul_nonneg (by grind) (by grind)
        grind
      have hne : b ≠ 0 := by grind
      rw [Rat.mul_inv_cancel b hne] at hm
      grind
  exact Rat.mul_pos ha hinv

private theorem rat_div_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  by_cases ha0 : a = 0
  · subst ha0; rw [Rat.div_def]; grind
  · have hpos : 0 < a / b := rat_div_pos (by grind) hb
    grind

private theorem rat_le_div_iff {a b c : Rat} (hc : 0 < c) : a ≤ b / c ↔ a * c ≤ b := by
  have hcne : c ≠ 0 := by grind
  constructor
  · intro h
    have hm := Rat.mul_nonneg (a := b / c - a) (b := c) (by grind) (by grind)
    have hcan : (b / c) * c = b := rat_div_mul_cancel hcne
    grind
  · intro h
    have hm := rat_div_nonneg (a := b - a * c) (b := c) (by grind) hc
    have hsplit : (b - a * c) / c = b / c - a := by
      rw [Rat.div_def, Rat.div_def]
      have h1 : (a * c) * c⁻¹ = a := by
        rw [Rat.mul_assoc, Rat.mul_inv_cancel c hcne, Rat.mul_one]
      grind
    grind

private theorem rat_div_le_iff {a b c : Rat} (hc : 0 < c) : a / c ≤ b ↔ a ≤ b * c := by
  have hcne : c ≠ 0 := by grind
  constructor
  · intro h
    have hm := Rat.mul_nonneg (a := b - a / c) (b := c) (by grind) (by grind)
    have hcan : (a / c) * c = a := rat_div_mul_cancel hcne
    grind
  · intro h
    have hm := rat_div_nonneg (a := b * c - a) (b := c) (by grind) hc
    have hsplit : (b * c - a) / c = b - a / c := by
      rw [Rat.div_def, Rat.div_def]
      have h1 : (b * c) * c⁻¹ = b := by
        rw [Rat.mul_assoc, Rat.mul_inv_cancel c hcne, Rat.mul_one]
      grind
    grind

private theorem rat_lt_div_iff {a b c : Rat} (hc : 0 < c) : a < b / c ↔ a * c < b := by
  have hcne : c ≠ 0 := by grind
  constructor
  · intro h
    have hm := Rat.mul_pos (a := b / c - a) (b := c) (by grind) hc
    have hcan : (b / c) * c = b := rat_div_mul_cancel hcne
    grind
  · intro h
    have hm := rat_div_pos (a := b - a * c) (b := c) (by grind) hc
    have hsplit : (b - a * c) / c = b / c - a := by
      rw [Rat.div_def, Rat.div_def]
      have h1 : (a * c) * c⁻¹ = a := by
        rw [Rat.mul_assoc, Rat.mul_inv_cancel c hcne, Rat.mul_one]
      grind
    grind

private theorem rat_div_lt_iff {a b c : Rat} (hc : 0 < c) : a / c < b ↔ a < b * c := by
  have hcne : c ≠ 0 := by grind
  constructor
  · intro h
    have hm := Rat.mul_pos (a := b - a / c) (b := c) (by grind) hc
    have hcan : (a / c) * c = a := rat_div_mul_cancel hcne
    grind
  · intro h
    have hm := rat_div_pos (a := b * c - a) (b := c) (by grind) hc
    have hsplit : (b * c - a) / c = b - a / c := by
      rw [Rat.div_def, Rat.div_def]
      have h1 : (b * c) * c⁻¹ = b := by
        rw [Rat.mul_assoc, Rat.mul_inv_cancel c hcne, Rat.mul_one]
      grind
    grind

private theorem rat_div_eq_iff {a b c : Rat} (hc : c ≠ 0) : a / c = b ↔ a = b * c := by
  constructor
  · intro h; subst h; exact (rat_div_mul_cancel hc).symm
  · intro h; subst h; rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel c hc, Rat.mul_one]

private theorem rpow_nonneg {x : Rat} (hx : 0 ≤ x) : ∀ n, 0 ≤ rpow x n
  | 0 => by simp [rpow]; grind
  | n + 1 => Rat.mul_nonneg hx (rpow_nonneg hx n)

private theorem rpow_pos {x : Rat} (hx : 0 < x) : ∀ n, 0 < rpow x n
  | 0 => by simp [rpow]; grind
  | n + 1 => Rat.mul_pos hx (rpow_pos hx n)

private theorem rpow_ne_zero {x : Rat} (hx : x ≠ 0) : ∀ n, rpow x n ≠ 0
  | 0 => by simp [rpow]
  | n + 1 => by
      simp only [rpow]
      intro h0
      cases Rat.mul_eq_zero.mp h0 with
      | inl h => exact hx h
      | inr h => exact rpow_ne_zero hx n h

private theorem rpow_mul_distrib (x y : Rat) : ∀ n, rpow (x * y) n = rpow x n * rpow y n
  | 0 => by simp [rpow]
  | n + 1 => by simp only [rpow, rpow_mul_distrib x y n]; grind

private theorem rpow_add (x : Rat) : ∀ m n, rpow x (m + n) = rpow x m * rpow x n
  | 0, n => by simp [rpow]
  | m + 1, n => by
      rw [Nat.succ_add]
      simp only [rpow, rpow_add x m n]
      grind

private theorem rpow_mul_exp (x : Rat) (a : Nat) : ∀ b, rpow (rpow x a) b = rpow x (a * b)
  | 0 => by simp [rpow]
  | b + 1 => by
      simp only [rpow, rpow_mul_exp x a b]
      rw [Nat.mul_succ, rpow_add, Rat.mul_comm]

private theorem rpow_mono_base {x y : Rat} (hx : 0 ≤ x) (hxy : x ≤ y) :
    ∀ n, rpow x n ≤ rpow y n
  | 0 => by simp [rpow]
  | n + 1 => by
      have ih := rpow_mono_base hx hxy n
      have hxn := rpow_nonneg hx n
      have hy : 0 ≤ y := by grind
      have h1 : x * rpow x n ≤ y * rpow x n := by
        have h := Rat.mul_nonneg (a := y - x) (b := rpow x n) (by grind) hxn
        grind
      have h2 : y * rpow x n ≤ y * rpow y n := by
        have h := Rat.mul_nonneg (a := y) (b := rpow y n - rpow x n) hy (by grind)
        grind
      change x * rpow x n ≤ y * rpow y n
      grind

private theorem rpow_lt_one {x : Rat} (hx0 : 0 < x) (hx1 : x < 1) :
    ∀ {n : Nat}, 0 < n → rpow x n < 1
  | 0, h => absurd h (Nat.lt_irrefl 0)
  | 1, _ => by simp [rpow]; exact hx1
  | n + 2, _ => by
      have ih := rpow_lt_one hx0 hx1 (Nat.succ_pos n)
      have hpos := rpow_pos hx0 (n + 1)
      have hm := Rat.mul_pos (a := 1 - x) (b := rpow x (n + 1)) (by grind) hpos
      change x * rpow x (n + 1) < 1
      grind

private theorem rpow_one (n : Nat) : rpow 1 n = 1 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [rpow, ih]

private theorem natCast_le_rat {a b : Nat} (h : a ≤ b) : (a : Rat) ≤ (b : Rat) := by
  have h1 : (a : Int) ≤ (b : Int) := Int.ofNat_le.mpr h
  exact Rat.intCast_le_intCast.mpr h1

private theorem natCast_lt_rat {a b : Nat} (h : a < b) : (a : Rat) < (b : Rat) := by
  have h1 : (a : Int) < (b : Int) := Int.ofNat_lt.mpr h
  exact Rat.intCast_lt_intCast.mpr h1

private theorem rpow_div_distrib (x y : Rat) (hy : y ≠ 0) :
    ∀ n, rpow (x / y) n = rpow x n / rpow y n
  | 0 => by simp [rpow]; grind
  | n + 1 => by
      have ih := rpow_div_distrib x y hy n
      have hyn : rpow y n ≠ 0 := rpow_ne_zero hy n
      have hinv : (y * rpow y n)⁻¹ = y⁻¹ * (rpow y n)⁻¹ := by
        have hprod : (y * rpow y n) * (y⁻¹ * (rpow y n)⁻¹) = 1 := by
          calc (y * rpow y n) * (y⁻¹ * (rpow y n)⁻¹)
              = (y * y⁻¹) * (rpow y n * (rpow y n)⁻¹) := by grind
            _ = 1 * 1 := by rw [Rat.mul_inv_cancel y hy, Rat.mul_inv_cancel (rpow y n) hyn]
            _ = 1 := by grind
        have hne : y * rpow y n ≠ 0 := by
          intro h0
          rw [h0, Rat.zero_mul] at hprod
          grind
        calc (y * rpow y n)⁻¹
            = (y * rpow y n)⁻¹ * ((y * rpow y n) * (y⁻¹ * (rpow y n)⁻¹)) := by rw [hprod]; grind
          _ = ((y * rpow y n)⁻¹ * (y * rpow y n)) * (y⁻¹ * (rpow y n)⁻¹) := by grind
          _ = 1 * (y⁻¹ * (rpow y n)⁻¹) := by rw [Rat.inv_mul_cancel _ hne]
          _ = y⁻¹ * (rpow y n)⁻¹ := by grind
      change (x / y) * rpow (x / y) n = (x * rpow x n) / (y * rpow y n)
      rw [ih, Rat.div_def, Rat.div_def, Rat.div_def, hinv]
      grind

private theorem pow2Rat_sq (n : Nat) : pow2Rat n * pow2Rat n = rpow 4 n := by
  unfold pow2Rat
  rw [← rpow_mul_distrib]
  have h : (2 : Rat) * 2 = 4 := by grind
  rw [h]

private theorem pow2Rat_pos (n : Nat) : 0 < pow2Rat n :=
  rpow_pos (by grind) n

private theorem pow2Int_pos (m : Int) : 0 < pow2Int m := by
  unfold pow2Int
  split
  · exact pow2Rat_pos _
  · exact rat_div_pos (by grind) (pow2Rat_pos _)

private theorem bernoulli_rat (u : Rat) (hu : -1 ≤ u) :
    ∀ n : Nat, 1 + (n : Rat) * u ≤ rpow (1 + u) n
  | 0 => by simp [rpow]; grind
  | n + 1 => by
      have ih := bernoulli_rat u hu n
      have h1u : 0 ≤ 1 + u := by grind
      have hmul : (1 + u) * (1 + (n : Rat) * u) ≤ (1 + u) * rpow (1 + u) n := by
        have h := Rat.mul_nonneg h1u (a := 1 + u) (b := rpow (1 + u) n - (1 + (n : Rat) * u)) (by grind)
        grind
      have hsq : 0 ≤ (n : Rat) * (u * u) := Rat.mul_nonneg (by grind) (sq_nonneg u)
      have hexp : 1 + ((n + 1 : Nat) : Rat) * u ≤ (1 + u) * (1 + (n : Rat) * u) := by
        have hcast : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by grind
        rw [hcast]
        grind
      change 1 + ((n + 1 : Nat) : Rat) * u ≤ (1 + u) * rpow (1 + u) n
      grind

private theorem sumFin_const_zero : {n : Nat} → sumFin (fun (_ : Fin n) => (0 : Rat)) = 0
  | 0 => rfl
  | n + 1 => by simp [sumFin, sumFin_const_zero (n := n)]; grind

private theorem sumFin_add : {n : Nat} → (f g : Fin n → Rat) →
    sumFin (fun i => f i + g i) = sumFin f + sumFin g
  | 0, _, _ => by simp [sumFin]; grind
  | n + 1, f, g => by simp only [sumFin, sumFin_add (n := n)]; grind

private theorem sumFin_sub : {n : Nat} → (f g : Fin n → Rat) →
    sumFin (fun i => f i - g i) = sumFin f - sumFin g
  | 0, _, _ => by simp [sumFin]; grind
  | n + 1, f, g => by simp only [sumFin, sumFin_sub (n := n)]; grind

private theorem sumFin_mul_left : {n : Nat} → (c : Rat) → (f : Fin n → Rat) →
    sumFin (fun i => c * f i) = c * sumFin f
  | 0, _, _ => by simp [sumFin]
  | n + 1, c, f => by simp only [sumFin, sumFin_mul_left (n := n)]; grind

private theorem sumFin_nonneg : {n : Nat} → {f : Fin n → Rat} →
    (∀ i, 0 ≤ f i) → 0 ≤ sumFin f
  | 0, _, _ => by simp [sumFin]
  | n + 1, f, hf => by
      simp only [sumFin]
      have h0 := hf 0
      have hr := sumFin_nonneg (n := n) (fun i => hf i.succ)
      grind

private theorem sumFin_le_sumFin : {n : Nat} → {f g : Fin n → Rat} →
    (∀ i, f i ≤ g i) → sumFin f ≤ sumFin g
  | 0, _, _, _ => by simp [sumFin]
  | n + 1, f, g, hfg => by
      simp only [sumFin]
      have h0 := hfg 0
      have hr := sumFin_le_sumFin (n := n) (fun i => hfg i.succ)
      grind

private theorem sumFin_lt_sumFin_of_exists : {n : Nat} → {f g : Fin n → Rat} →
    (∀ i, f i ≤ g i) → (∃ i, f i < g i) → sumFin f < sumFin g
  | 0, _, _, _, ⟨i, _⟩ => Fin.elim0 i
  | n + 1, f, g, hle, ⟨i, hlt⟩ => by
      simp only [sumFin]
      cases i using Fin.cases with
      | zero =>
          have hr := sumFin_le_sumFin (n := n) (fun k => hle k.succ)
          grind
      | succ k =>
          have h0 := hle 0
          have hr := sumFin_lt_sumFin_of_exists (n := n) (fun r => hle r.succ) ⟨k, hlt⟩
          grind

private theorem sumFin_congr : {n : Nat} → {f g : Fin n → Rat} →
    (∀ i, f i = g i) → sumFin f = sumFin g
  | 0, _, _, _ => rfl
  | n + 1, f, g, hfg => by
      simp only [sumFin, hfg 0, sumFin_congr (n := n) (fun i => hfg i.succ)]

private theorem sumFin_const : {n : Nat} → (c : Rat) →
    sumFin (fun (_ : Fin n) => c) = (n : Rat) * c
  | 0, _ => by simp [sumFin]
  | n + 1, c => by
      simp only [sumFin, sumFin_const (n := n)]
      have hcast : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by grind
      rw [hcast]; grind

private theorem sumFin_elem_le : {n : Nat} → (f : Fin n → Rat) → (j : Fin n) →
    (∀ i, 0 ≤ f i) → f j ≤ sumFin f
  | 0, _, j, _ => Fin.elim0 j
  | n + 1, f, j, hf => by
      cases j using Fin.cases with
      | zero =>
          simp only [sumFin]
          have hr := sumFin_nonneg (fun k => hf k.succ)
          grind
      | succ k =>
          simp only [sumFin]
          have h0 := hf 0
          have hr := sumFin_elem_le (fun r => f r.succ) k (fun r => hf r.succ)
          grind

private theorem sumFin_eq_zero_imp : {n : Nat} → {f : Fin n → Rat} →
    (∀ i, 0 ≤ f i) → sumFin f = 0 → ∀ i, f i = 0 := by
  intro n f hf h0 i
  have hle := sumFin_elem_le f i hf
  have hnn := hf i
  grind

private theorem prodFin_nonneg : {n : Nat} → {f : Fin n → Rat} →
    (∀ i, 0 ≤ f i) → 0 ≤ prodFin f
  | 0, _, _ => by simp [prodFin]; grind
  | n + 1, f, hf => Rat.mul_nonneg (hf 0) (prodFin_nonneg (n := n) (fun i => hf i.succ))

private theorem prodFin_pos : {n : Nat} → {f : Fin n → Rat} →
    (∀ i, 0 < f i) → 0 < prodFin f
  | 0, _, _ => by simp [prodFin]; grind
  | n + 1, f, hf => Rat.mul_pos (hf 0) (prodFin_pos (n := n) (fun i => hf i.succ))

private theorem prodFin_ne_zero : {n : Nat} → {f : Fin n → Rat} →
    (∀ i, f i ≠ 0) → prodFin f ≠ 0
  | 0, _, _ => by simp [prodFin]
  | n + 1, f, hf => by
      simp only [prodFin]
      intro h0
      cases Rat.mul_eq_zero.mp h0 with
      | inl h => exact hf 0 h
      | inr h => exact prodFin_ne_zero (n := n) (fun i => hf i.succ) h

private theorem prodFin_congr : {n : Nat} → {f g : Fin n → Rat} →
    (∀ i, f i = g i) → prodFin f = prodFin g
  | 0, _, _, _ => rfl
  | n + 1, _, _, hfg => by
      simp only [prodFin, hfg 0, prodFin_congr (n := n) (fun i => hfg i.succ)]

private theorem prodFin_eq_zero_of_exists : {n : Nat} → {f : Fin n → Rat} →
    (∃ i, f i = 0) → prodFin f = 0
  | 0, _, ⟨i, _⟩ => Fin.elim0 i
  | n + 1, f, ⟨i, hi⟩ => by
      simp only [prodFin]
      cases i using Fin.cases with
      | zero => simp [hi]
      | succ k =>
          have hr := prodFin_eq_zero_of_exists (n := n) (f := fun r => f r.succ) ⟨k, hi⟩
          simp [hr]

private theorem prodFin_div : {n : Nat} → (f g : Fin n → Rat) → (∀ i, g i ≠ 0) →
    prodFin (fun i => f i / g i) = prodFin f / prodFin g
  | 0, _, _, _ => by simp [prodFin]; grind
  | n + 1, f, g, hg => by
      simp only [prodFin, prodFin_div (n := n) (fun i => f i.succ) (fun i => g i.succ) (fun i => hg i.succ)]
      have hne0 : g 0 ≠ 0 := hg 0
      have hne1 : prodFin (fun i => g i.succ) ≠ 0 := prodFin_ne_zero (fun i => hg i.succ)
      have hne : g 0 * prodFin (fun i => g i.succ) ≠ 0 := by
        intro h0
        cases Rat.mul_eq_zero.mp h0 with
        | inl h => exact hne0 h
        | inr h => exact hne1 h
      rw [eq_comm, rat_div_eq_iff hne]
      calc f 0 * prodFin (fun i => f i.succ)
          = ((f 0 / g 0) * g 0) * ((prodFin (fun i => f i.succ) / prodFin (fun i => g i.succ)) *
              prodFin (fun i => g i.succ)) := by
            rw [rat_div_mul_cancel hne0, rat_div_mul_cancel hne1]
        _ = (f 0 / g 0) * (prodFin (fun i => f i.succ) / prodFin (fun i => g i.succ)) *
              (g 0 * prodFin (fun i => g i.succ)) := by grind

private theorem prodFin_rpow_four : {n : Nat} → (b : Fin n → Nat) →
    prodFin (fun i => rpow 4 (b i)) = rpow 4 (sumNatFin b)
  | 0, _ => by simp [prodFin, sumNatFin, rpow]
  | n + 1, b => by
      simp only [prodFin, sumNatFin, prodFin_rpow_four (n := n), rpow_add]

private theorem normSq_nonneg {d : Nat} (x : Fin d → Rat) : 0 ≤ normSq x :=
  sumFin_nonneg (fun i => sq_nonneg (x i))

private theorem normSq_scale {d : Nat} (c : Rat) (x : Fin d → Rat) :
    normSq (fun i => c * x i) = (c * c) * normSq x := by
  unfold normSq dot
  rw [← sumFin_mul_left (c * c)]
  exact sumFin_congr (fun i => by grind)

private theorem dot_scale_left {d : Nat} (c : Rat) (x y : Fin d → Rat) :
    dot (fun i => c * x i) y = c * dot x y := by
  unfold dot
  rw [← sumFin_mul_left c]
  exact sumFin_congr (fun i => by grind)

private theorem normSq_sub {d : Nat} (x y : Fin d → Rat) :
    normSq (fun i => x i - y i) = normSq x - 2 * dot x y + normSq y := by
  unfold normSq dot
  have h1 : sumFin (fun i => (x i - y i) * (x i - y i)) =
      sumFin (fun i => (x i * x i - 2 * (x i * y i)) + y i * y i) :=
    sumFin_congr (fun i => by grind)
  rw [h1, sumFin_add, sumFin_sub, sumFin_mul_left]

private theorem cauchy_schwarz {d : Nat} (x y : Fin d → Rat) :
    dot x y * dot x y ≤ normSq x * normSq y := by
  by_cases hx : normSq x = 0
  · have hzero : ∀ i : Fin d, x i = 0 := by
      intro i
      have hsq : x i * x i = 0 := sumFin_eq_zero_imp (fun k => sq_nonneg (x k)) hx i
      by_cases hxi : x i = 0
      · exact hxi
      · have := sq_pos_of_ne_zero hxi; grind
    have hd : dot x y = 0 := by
      unfold dot
      rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun i => by rw [hzero i]; grind), sumFin_const_zero]
    rw [hd, hx]; grind
  · have hpos : 0 < normSq x := by have := normSq_nonneg x; grind
    let t : Rat := dot x y / normSq x
    have hnn : 0 ≤ normSq (fun i => t * x i - y i) := normSq_nonneg _
    rw [normSq_sub, normSq_scale, dot_scale_left] at hnn
    have ht1 : t * normSq x = dot x y := rat_div_mul_cancel hx
    have hsq : (t * t) * normSq x = (dot x y * dot x y) / normSq x := by
      calc (t * t) * normSq x = t * (t * normSq x) := by grind
        _ = t * dot x y := by rw [ht1]
        _ = (dot x y * dot x y) / normSq x := by
            unfold t; rw [Rat.div_def, Rat.div_def]; grind
    have hlin : t * dot x y = (dot x y * dot x y) / normSq x := by
      unfold t; rw [Rat.div_def, Rat.div_def]; grind
    rw [hsq, hlin] at hnn
    have hmul := Rat.mul_nonneg (a := normSq y - (dot x y * dot x y) / normSq x) (b := normSq x) (by grind) (by grind)
    have hcan : ((dot x y * dot x y) / normSq x) * normSq x = dot x y * dot x y := rat_div_mul_cancel hx
    grind

private theorem rpow_four_mono {n m : Nat} (hnm : n ≤ m) : rpow (4 : Rat) n ≤ rpow (4 : Rat) m := by
  induction hnm with
  | refl => exact Rat.le_refl
  | @step k _ ih =>
      simp only [rpow]
      have hp : 0 ≤ rpow (4 : Rat) k := rpow_nonneg (by grind) k
      grind

/-! ## Group 1 (`W3-2A + W3-2B`): Bit-Weaving `PrefixCode b_hi*` & Adaptive Q4 Impossibility -/

theorem thm_g1_prefix_code_soundness_and_bhi_wall :
    (∀ {D : Nat} (x w w_hi : Fin D → Rat) (x_norm r_hat δ τ : Rat),
      0 ≤ x_norm → 0 ≤ r_hat → 0 ≤ δ →
      normSq x ≤ x_norm * x_norm →
      normSq (fun i => w i - w_hi i) ≤ r_hat * r_hat →
      dot x w_hi + (1 + δ) * x_norm * r_hat < τ →
      dot x w < τ) ∧
    (∀ (D_eff c_g γ : Rat) (b_hi : Nat),
      0 < D_eff → 0 < c_g → 0 < γ →
      (D_eff * ((c_g / (2 * pow2Rat b_hi)) * (c_g / (2 * pow2Rat b_hi))) < γ * γ ↔
        D_eff * (c_g * c_g) < 4 * (γ * γ) * rpow 4 b_hi)) ∧
    (let D_eff : Rat := 2048
     let c_64 : Rat := (75 : Rat) / 16
     let γ : Rat := (32 : Rat) / 5
     let lhs : Rat := D_eff * (c_64 * c_64)
     17 * (4 * (γ * γ) * rpow 4 2) < lhs ∧
     4 * (γ * γ) * rpow 4 4 < lhs ∧
     lhs < 4 * (γ * γ) * rpow 4 5) := by
  refine ⟨?_, ?_, ?_⟩
  · intro D x w w_hi x_norm r_hat δ τ hxn hrh hδ hxs hrs hpr
    let r : Fin D → Rat := fun i => w i - w_hi i
    have hsplit : dot x w = dot x w_hi + dot x r := by
      unfold dot r
      rw [← sumFin_add]
      exact sumFin_congr (fun i => by grind)
    have hcs : dot x r * dot x r ≤ normSq x * normSq r := cauchy_schwarz x r
    have hnr_nn : 0 ≤ normSq r := normSq_nonneg r
    have hnx_nn : 0 ≤ normSq x := normSq_nonneg x
    have hprod : normSq x * normSq r ≤ (x_norm * r_hat) * (x_norm * r_hat) := by
      have h1 : normSq x * normSq r ≤ (x_norm * x_norm) * normSq r := by
        have := Rat.mul_nonneg (a := x_norm * x_norm - normSq x) (b := normSq r) (by grind) hnr_nn
        grind
      have h2 : (x_norm * x_norm) * normSq r ≤ (x_norm * x_norm) * (r_hat * r_hat) := by
        have := Rat.mul_nonneg (a := x_norm * x_norm) (b := r_hat * r_hat - normSq r) (sq_nonneg x_norm) (by grind)
        grind
      grind
    have hle_xr : dot x r ≤ x_norm * r_hat := by
      have hxr_nn : 0 ≤ x_norm * r_hat := Rat.mul_nonneg hxn hrh
      by_cases hgt : dot x r ≤ x_norm * r_hat
      · exact hgt
      · have hpos : 0 < dot x r - x_norm * r_hat := by grind
        have hsum : 0 < dot x r + x_norm * r_hat := by grind
        have hdiff := Rat.mul_pos hpos hsum
        grind
    have hδ_term : 0 ≤ δ * (x_norm * r_hat) := Rat.mul_nonneg hδ (Rat.mul_nonneg hxn hrh)
    rw [hsplit]
    grind
  · intro D_eff c_g γ b_hi hD hc hγ
    have hpow : 0 < rpow 4 b_hi := rpow_pos (by grind) b_hi
    have hden : 0 < 4 * rpow 4 b_hi := Rat.mul_pos (by grind) hpow
    have h2p : 0 < 2 * pow2Rat b_hi := Rat.mul_pos (by grind) (pow2Rat_pos b_hi)
    have hsq : (2 * pow2Rat b_hi) * (2 * pow2Rat b_hi) = 4 * rpow 4 b_hi := by
      calc (2 * pow2Rat b_hi) * (2 * pow2Rat b_hi)
          = 4 * (pow2Rat b_hi * pow2Rat b_hi) := by grind
        _ = 4 * rpow 4 b_hi := by rw [pow2Rat_sq]
    have hfrac : D_eff * ((c_g / (2 * pow2Rat b_hi)) * (c_g / (2 * pow2Rat b_hi))) =
        (D_eff * (c_g * c_g)) / (4 * rpow 4 b_hi) := by
      rw [eq_comm, rat_div_eq_iff (by grind)]
      rw [← hsq]
      have hcan : (c_g / (2 * pow2Rat b_hi)) * (2 * pow2Rat b_hi) = c_g :=
        rat_div_mul_cancel (by grind)
      calc D_eff * (c_g * c_g)
          = D_eff * (((c_g / (2 * pow2Rat b_hi)) * (2 * pow2Rat b_hi)) *
              ((c_g / (2 * pow2Rat b_hi)) * (2 * pow2Rat b_hi))) := by rw [hcan]
        _ = D_eff * ((c_g / (2 * pow2Rat b_hi)) * (c_g / (2 * pow2Rat b_hi))) *
              ((2 * pow2Rat b_hi) * (2 * pow2Rat b_hi)) := by grind
    rw [hfrac, rat_div_lt_iff hden]
    constructor <;> intro h <;> grind
  · decide +kernel

private theorem grayEncode_shiftRight (k n : Nat) :
    grayEncode k >>> n = grayEncode (k >>> n) := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [grayEncode, Nat.testBit_shiftRight, Nat.testBit_xor]
  have h : 1 + (n + i) = n + (1 + i) := by omega
  rw [h]

private theorem grayEncode_injective : ∀ (a b : Nat), grayEncode a = grayEncode b → a = b := by
  intro a
  induction a using Nat.strongRecOn with
  | ind a ih =>
      intro b h
      by_cases ha0 : a = 0
      · subst ha0
        by_cases hb0 : b = 0
        · exact hb0.symm
        · have hgt : ∃ j, b.testBit j = true ∧ ∀ m, j < m → b.testBit m = false := by
            let rec findTop (x : Nat) (hx : 0 < x) :
                ∃ j, x.testBit j = true ∧ ∀ m, j < m → x.testBit m = false := by
              by_cases h1 : x = 1
              · subst h1
                refine ⟨0, by decide, ?_⟩
                intro m hm
                cases m with
                | zero => omega
                | succ k => simp [Nat.testBit_succ]
              · have hx2 : 0 < x / 2 := by omega
                obtain ⟨j, hj, hmax⟩ := findTop (x / 2) hx2
                refine ⟨j + 1, ?_, ?_⟩
                · simpa [Nat.testBit_succ] using hj
                · intro m hm
                  cases m with
                  | zero => omega
                  | succ k =>
                      simpa [Nat.testBit_succ] using hmax k (by omega)
            exact findTop b (by omega)
          obtain ⟨j, hj, hmax⟩ := hgt
          have hbit := congrArg (fun x => x.testBit j) h
          simp only [grayEncode, Nat.testBit_xor, Nat.testBit_shiftRight, Nat.zero_testBit,
            Bool.false_xor] at hbit
          have hj1 : b.testBit (1 + j) = false := hmax (1 + j) (by omega)
          rw [hj, hj1] at hbit
          simp at hbit
      · have hsh : grayEncode (a >>> 1) = grayEncode (b >>> 1) := by
          have := congrArg (· >>> 1) h
          simpa [grayEncode_shiftRight] using this
        have hlt : a >>> 1 < a := by
          rw [Nat.shiftRight_eq_div_pow]
          omega
        have hdiv : a >>> 1 = b >>> 1 := ih (a >>> 1) hlt (b >>> 1) hsh
        have hbit0 := congrArg (fun x => x.testBit 0) h
        simp only [grayEncode, Nat.testBit_xor, Nat.testBit_shiftRight] at hbit0
        have h1eq : a.testBit (1 + 0) = b.testBit (1 + 0) := by
          have := congrArg (fun x => x.testBit 0) hdiv
          simpa [Nat.testBit_shiftRight] using this
        rw [h1eq] at hbit0
        have ha0b0 : a.testBit 0 = b.testBit 0 := by
          cases h1 : a.testBit 0 <;> cases h2 : b.testBit 0 <;> cases h3 : b.testBit (1 + 0) <;>
            simp_all
        have hmod : a % 2 = b % 2 := by
          rw [Nat.testBit_zero, Nat.testBit_zero] at ha0b0
          by_cases h1 : a % 2 = 1 <;> by_cases h2 : b % 2 = 1 <;> simp_all <;> omega
        rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow] at hdiv
        omega

theorem thm_g1_gray_code_prefix_invariance_and_diameter :
    (∀ (b_lo k1 k2 : Nat),
      (k1 >>> b_lo = k2 >>> b_lo) ↔ (grayEncode k1 >>> b_lo = grayEncode k2 >>> b_lo)) ∧
    (∀ (b_lo k1 k2 : Nat),
      k1 >>> b_lo = k2 >>> b_lo →
      rabs ((k1 : Rat) - (k2 : Rat)) ≤ ((2 ^ b_lo - 1 : Nat) : Rat)) ∧
    (∀ (b_lo : Nat),
      ∃ k1 k2 : Nat, k1 >>> b_lo = k2 >>> b_lo ∧
        rabs ((k1 : Rat) - (k2 : Rat)) = ((2 ^ b_lo - 1 : Nat) : Rat)) ∧
    (∀ (b_lo : Nat) (q : Nat → Rat) (B : Rat),
      (∀ k1 k2 : Nat, grayEncode k1 >>> b_lo = grayEncode k2 >>> b_lo → rabs (q k1 - q k2) ≤ B) ↔
      (∀ k1 k2 : Nat, k1 >>> b_lo = k2 >>> b_lo → rabs (q k1 - q k2) ≤ B)) := by
  have hiff : ∀ (b_lo k1 k2 : Nat),
      (k1 >>> b_lo = k2 >>> b_lo) ↔ (grayEncode k1 >>> b_lo = grayEncode k2 >>> b_lo) := by
    intro b_lo k1 k2
    rw [grayEncode_shiftRight, grayEncode_shiftRight]
    constructor
    · intro h; rw [h]
    · intro h; exact grayEncode_injective _ _ h
  refine ⟨hiff, ?_, ?_, ?_⟩
  · intro b_lo k1 k2 h
    rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow] at h
    have hp : 0 < 2 ^ b_lo := Nat.pow_pos (by decide)
    have h1 := Nat.div_add_mod k1 (2 ^ b_lo)
    have h2 := Nat.div_add_mod k2 (2 ^ b_lo)
    rw [h] at h1
    have hm1 : k1 % 2 ^ b_lo < 2 ^ b_lo := Nat.mod_lt k1 hp
    have hm2 : k2 % 2 ^ b_lo < 2 ^ b_lo := Nat.mod_lt k2 hp
    have hle1 : k1 ≤ k2 + (2 ^ b_lo - 1) := by omega
    have hle2 : k2 ≤ k1 + (2 ^ b_lo - 1) := by omega
    have hr1 : (k1 : Rat) ≤ (k2 : Rat) + ((2 ^ b_lo - 1 : Nat) : Rat) := by
      have := natCast_le_rat hle1
      grind
    have hr2 : (k2 : Rat) ≤ (k1 : Rat) + ((2 ^ b_lo - 1 : Nat) : Rat) := by
      have := natCast_le_rat hle2
      grind
    unfold rabs
    split <;> grind
  · intro b_lo
    refine ⟨0, 2 ^ b_lo - 1, ?_, ?_⟩
    · rw [Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
      have hp : 0 < 2 ^ b_lo := Nat.pow_pos (by decide)
      have hdiv : (2 ^ b_lo - 1) / 2 ^ b_lo = 0 := Nat.div_eq_of_lt (by omega)
      simp [hdiv]
    · unfold rabs
      have h0 : (0 : Rat) - ((2 ^ b_lo - 1 : Nat) : Rat) ≤ 0 := by grind
      split <;> grind
  · intro b_lo q B
    constructor
    · intro hg k1 k2 h
      exact hg k1 k2 ((hiff b_lo k1 k2).mp h)
    · intro hb k1 k2 h
      exact hb k1 k2 ((hiff b_lo k1 k2).mpr h)

private def listSum : List Rat → Rat
  | [] => 0
  | x :: xs => x + listSum xs

private def listProd : List Rat → Rat
  | [] => 1
  | x :: xs => x * listProd xs

private theorem listSum_nonneg : ∀ {xs : List Rat}, (∀ x ∈ xs, 0 ≤ x) → 0 ≤ listSum xs
  | [], _ => by simp [listSum]
  | x :: xs, hx => by
      simp only [listSum]
      have h0 : 0 ≤ x := hx x (by simp)
      have hr : 0 ≤ listSum xs := listSum_nonneg (fun y hy => hx y (by simp [hy]))
      grind

private theorem listSum_eq_zero_imp : ∀ {xs : List Rat},
    (∀ x ∈ xs, 0 ≤ x) → listSum xs = 0 → ∀ x ∈ xs, x = 0
  | [], _, _, _, h => by simp at h
  | x :: xs, hx, h0, y, hy => by
      simp only [listSum] at h0
      have hx0 : 0 ≤ x := hx x (by simp)
      have hxs : 0 ≤ listSum xs := listSum_nonneg (fun z hz => hx z (by simp [hz]))
      have hx_eq : x = 0 := by grind
      have hxs_eq : listSum xs = 0 := by grind
      simp only [List.mem_cons] at hy
      cases hy with
      | inl heq => rw [heq]; exact hx_eq
      | inr hmem => exact listSum_eq_zero_imp (fun z hz => hx z (by simp [hz])) hxs_eq y hmem

private theorem listProd_eq_zero_of_mem : ∀ {xs : List Rat}, (0 : Rat) ∈ xs → listProd xs = 0
  | [], h => by simp at h
  | x :: xs, h => by
      simp only [List.mem_cons] at h
      simp only [listProd]
      cases h with
      | inl heq => rw [← heq]; simp
      | inr hmem => rw [listProd_eq_zero_of_mem hmem]; simp

private theorem am_gm_list : ∀ (xs : List Rat), (∀ x ∈ xs, 0 ≤ x) →
    rpow (xs.length : Rat) xs.length * listProd xs ≤ rpow (listSum xs) xs.length
  | [], _ => by simp [rpow, listProd, listSum]
  | [x], _ => by simp [rpow, listProd, listSum]; grind
  | x :: y :: rest, hx => by
      let tail := y :: rest
      let m : Nat := tail.length
      have htail_nn : ∀ z ∈ tail, 0 ≤ z := fun z hz => hx z (by simp [tail, hz])
      have ih := am_gm_list tail htail_nn
      let S : Rat := listSum tail
      let P : Rat := listProd tail
      have hx0 : 0 ≤ x := hx x (by simp)
      have hS_nn : 0 ≤ S := listSum_nonneg htail_nn
      change rpow ((m + 1 : Nat) : Rat) (m + 1) * (x * P) ≤ rpow (x + S) (m + 1)
      by_cases hS0 : S = 0
      · have hy0 : y = 0 := listSum_eq_zero_imp htail_nn hS0 y (by simp [tail])
        have hP0 : P = 0 := listProd_eq_zero_of_mem (by rw [← hy0]; simp [tail])
        rw [hP0]
        have hrhs : 0 ≤ rpow (x + S) (m + 1) := rpow_nonneg (by grind) (m + 1)
        grind
      · have hS_pos : 0 < S := by grind
        have hm_nat : 0 < m := by simp [m, tail]
        have hm_pos : (0 : Rat) < (m : Rat) := natCast_lt_rat hm_nat
        have hm1_pos : (0 : Rat) < ((m + 1 : Nat) : Rat) := natCast_lt_rat (Nat.succ_pos m)
        let A : Rat := S / (m : Rat)
        have hA_pos : 0 < A := rat_div_pos hS_pos hm_pos
        have hS_eq : S = (m : Rat) * A := (rat_mul_div_cancel (by grind)).symm
        let u : Rat := (x - A) / (((m + 1 : Nat) : Rat) * A)
        have hden_pos : 0 < ((m + 1 : Nat) : Rat) * A := Rat.mul_pos hm1_pos hA_pos
        have h1u : 1 + u = (x + S) / (((m + 1 : Nat) : Rat) * A) := by
          have hden_ne : ((m + 1 : Nat) : Rat) * A ≠ 0 := by grind
          rw [eq_comm, rat_div_eq_iff hden_ne]
          have hcan : u * (((m + 1 : Nat) : Rat) * A) = x - A := rat_div_mul_cancel hden_ne
          have hcast : ((m + 1 : Nat) : Rat) = (m : Rat) + 1 := by grind
          rw [hS_eq]
          grind
        have hu_ge : -1 ≤ u := by
          have h1u_nn : 0 ≤ 1 + u := by rw [h1u]; exact rat_div_nonneg (by grind) hden_pos
          grind
        have hbern := bernoulli_rat u hu_ge (m + 1)
        have hlhs_bern : 1 + ((m + 1 : Nat) : Rat) * u = x / A := by
          have hAne : A ≠ 0 := by grind
          have hden_ne : ((m + 1 : Nat) : Rat) * A ≠ 0 := by grind
          have hmu : ((m + 1 : Nat) : Rat) * u = (x - A) / A := by
            rw [eq_comm, rat_div_eq_iff hAne]
            have hcan : u * (((m + 1 : Nat) : Rat) * A) = x - A := rat_div_mul_cancel hden_ne
            grind
          rw [hmu, eq_comm, rat_div_eq_iff hAne]
          have hcan2 : ((x - A) / A) * A = x - A := rat_div_mul_cancel hAne
          grind
        rw [hlhs_bern, h1u] at hbern
        have hden_pow_pos : 0 < rpow (((m + 1 : Nat) : Rat) * A) (m + 1) :=
          rpow_pos hden_pos (m + 1)
        rw [rpow_div_distrib _ _ (by grind)] at hbern
        have hstep1 : (x / A) * rpow (((m + 1 : Nat) : Rat) * A) (m + 1) ≤ rpow (x + S) (m + 1) :=
          (rat_le_div_iff hden_pow_pos).mp hbern
        have hsimpl : (x / A) * rpow (((m + 1 : Nat) : Rat) * A) (m + 1) =
            rpow ((m + 1 : Nat) : Rat) (m + 1) * x * rpow A m := by
          rw [rpow_mul_distrib]
          simp only [rpow]
          have hcanA : (x / A) * A = x := rat_div_mul_cancel (by grind)
          calc (x / A) * (((m + 1 : Nat) : Rat) * rpow ((m + 1 : Nat) : Rat) m * (A * rpow A m))
              = ((x / A) * A) * (((m + 1 : Nat) : Rat) * rpow ((m + 1 : Nat) : Rat) m) * rpow A m := by grind
            _ = x * (((m + 1 : Nat) : Rat) * rpow ((m + 1 : Nat) : Rat) m) * rpow A m := by rw [hcanA]
            _ = (((m + 1 : Nat) : Rat) * rpow ((m + 1 : Nat) : Rat) m) * x * rpow A m := by grind
        rw [hsimpl] at hstep1
        have hP_le_Am : P ≤ rpow A m := by
          have hm_pow_pos : 0 < rpow (m : Rat) m := rpow_pos hm_pos m
          have hAm : rpow A m = rpow S m / rpow (m : Rat) m := rpow_div_distrib S (m : Rat) (by grind) m
          rw [hAm, rat_le_div_iff hm_pow_pos, Rat.mul_comm]
          exact ih
        have hcoef_nn : 0 ≤ rpow ((m + 1 : Nat) : Rat) (m + 1) * x :=
          Rat.mul_nonneg (rpow_nonneg (by grind) (m + 1)) hx0
        have hstep2 : rpow ((m + 1 : Nat) : Rat) (m + 1) * x * P ≤
            rpow ((m + 1 : Nat) : Rat) (m + 1) * x * rpow A m := by
          have h := Rat.mul_nonneg hcoef_nn (b := rpow A m - P) (by grind)
          grind
        grind

private def extractMask : {D : Nat} → (Fin D → Bool) → (Fin D → Rat) → List Rat
  | 0, _, _ => []
  | _ + 1, S, a =>
      if S 0 then a 0 :: extractMask (fun i => S i.succ) (fun i => a i.succ)
      else extractMask (fun i => S i.succ) (fun i => a i.succ)

private theorem extractMask_length : {D : Nat} → (S : Fin D → Bool) → (a : Fin D → Rat) →
    (extractMask S a).length = countTrue S
  | 0, _, _ => rfl
  | n + 1, S, a => by
      have ih := extractMask_length (D := n) (fun i => S i.succ) (fun i => a i.succ)
      unfold countTrue at ih ⊢
      simp only [extractMask, sumNatFin]
      cases hS0 : S 0
      · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]; exact ih
      · simp only [↓reduceIte, List.length_cons]
        dsimp only at ih
        rw [ih]; omega

private theorem extractMask_sum : {D : Nat} → (S : Fin D → Bool) → (a : Fin D → Rat) →
    listSum (extractMask S a) = sumFin (fun j => if S j then a j else 0)
  | 0, _, _ => rfl
  | n + 1, S, a => by
      have ih := extractMask_sum (D := n) (fun i => S i.succ) (fun i => a i.succ)
      simp only [extractMask, sumFin]
      cases hS0 : S 0
      · simp only [Bool.false_eq_true, ↓reduceIte]; rw [ih]; grind
      · simp only [↓reduceIte, listSum]; rw [ih]

private theorem extractMask_prod : {D : Nat} → (S : Fin D → Bool) → (a : Fin D → Rat) →
    listProd (extractMask S a) = prodFin (fun j => if S j then a j else 1)
  | 0, _, _ => rfl
  | n + 1, S, a => by
      have ih := extractMask_prod (D := n) (fun i => S i.succ) (fun i => a i.succ)
      simp only [extractMask, prodFin]
      cases hS0 : S 0
      · simp only [Bool.false_eq_true, ↓reduceIte]; rw [ih]; grind
      · simp only [↓reduceIte, listProd]; rw [ih]

private theorem extractMask_nonneg : {D : Nat} → (S : Fin D → Bool) → (a : Fin D → Rat) →
    (∀ j, 0 ≤ a j) → ∀ x ∈ extractMask S a, 0 ≤ x
  | 0, _, _, _, _, hx => by simp [extractMask] at hx
  | n + 1, S, a, ha, x, hx => by
      simp only [extractMask] at hx
      cases hS0 : S 0 <;> simp [hS0] at hx
      · exact extractMask_nonneg (D := n) (fun i => S i.succ) (fun i => a i.succ) (fun i => ha i.succ) x hx
      · cases hx with
        | inl heq => rw [heq]; exact ha 0
        | inr hmem =>
            exact extractMask_nonneg (D := n) (fun i => S i.succ) (fun i => a i.succ) (fun i => ha i.succ) x hmem

private theorem countTrue_const_true : ∀ D : Nat, countTrue (fun _ : Fin D => true) = D
  | 0 => rfl
  | m + 1 => by
      have ih := countTrue_const_true m
      unfold countTrue at ih ⊢
      simp only [sumNatFin, ↓reduceIte] at ih ⊢
      omega

private theorem am_gm_fin {D : Nat} (a : Fin D → Rat) (ha : ∀ i, 0 ≤ a i) :
    rpow (D : Rat) D * prodFin a ≤ rpow (sumFin a) D := by
  have h1 := am_gm_list (extractMask (fun _ : Fin D => true) a)
    (extractMask_nonneg _ a ha)
  rw [extractMask_length, extractMask_sum, extractMask_prod] at h1
  have hcnt : countTrue (fun _ : Fin D => true) = D := countTrue_const_true D
  have hsum : sumFin (fun j : Fin D => if true then a j else 0) = sumFin a :=
    sumFin_congr (fun _ => rfl)
  have hprod : prodFin (fun j : Fin D => if true then a j else 1) = prodFin a :=
    prodFin_congr (fun _ => rfl)
  rw [hcnt, hsum, hprod] at h1
  exact h1

theorem thm_g1_finite_am_gm_and_adaptive_column_bit_wall :
    (∀ {D : Nat} (a : Fin D → Rat),
      (∀ i, 0 ≤ a i) →
      rpow (D : Rat) D * prodFin a ≤ rpow (sumFin a) D) ∧
    (∀ {D : Nat} (v : Fin D → Rat) (b : Fin D → Nat) (E : Rat),
      0 < E → (∀ j, 0 < v j) →
      adaptiveResidualEnergy v b ≤ E →
      rpow (D : Rat) D * prodFin v ≤ rpow E D * rpow 4 (sumNatFin b)) := by
  refine ⟨fun a ha => am_gm_fin a ha, ?_⟩
  intro D v b E hE hv hres
  let a : Fin D → Rat := fun j => v j / rpow 4 (b j)
  have ha_nn : ∀ j, 0 ≤ a j := fun j =>
    rat_div_nonneg (by have := hv j; grind) (rpow_pos (by grind) (b j))
  have ham := am_gm_fin a ha_nn
  have hsum_le : sumFin a ≤ E := hres
  have hsum_nn : 0 ≤ sumFin a := sumFin_nonneg ha_nn
  have hpow_le : rpow (sumFin a) D ≤ rpow E D := rpow_mono_base hsum_nn hsum_le D
  have hprod : prodFin a = prodFin v / rpow 4 (sumNatFin b) := by
    have h4ne : ∀ j : Fin D, rpow 4 (b j) ≠ 0 := fun j => by
      have := rpow_pos (x := (4 : Rat)) (by grind) (b j); grind
    calc prodFin a = prodFin v / prodFin (fun j => rpow 4 (b j)) := prodFin_div v _ h4ne
      _ = prodFin v / rpow 4 (sumNatFin b) := by rw [prodFin_rpow_four]
  have hchain : rpow (D : Rat) D * (prodFin v / rpow 4 (sumNatFin b)) ≤ rpow E D := by
    rw [← hprod]; grind
  have h4pos : 0 < rpow 4 (sumNatFin b) := rpow_pos (by grind) (sumNatFin b)
  have hmul : (rpow (D : Rat) D * prodFin v) / rpow 4 (sumNatFin b) ≤ rpow E D := by
    have heq : (rpow (D : Rat) D * prodFin v) / rpow 4 (sumNatFin b) =
        rpow (D : Rat) D * (prodFin v / rpow 4 (sumNatFin b)) := by
      rw [Rat.div_def, Rat.div_def]; grind
    rw [heq]; exact hchain
  exact (rat_div_le_iff h4pos).mp hmul

private theorem prodFin_mask_rpow_four : {D : Nat} → (S : Fin D → Bool) → (b : Fin D → Nat) →
    prodFin (fun j => if S j then rpow 4 (b j) else 1) = rpow 4 (sumNatFinMask S b)
  | 0, _, _ => by simp [prodFin, sumNatFinMask, sumNatFin, rpow]
  | n + 1, S, b => by
      have ih := prodFin_mask_rpow_four (D := n) (fun i => S i.succ) (fun i => b i.succ)
      unfold sumNatFinMask at ih ⊢
      simp only [prodFin, sumNatFin]
      cases hS0 : S 0
      · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]; rw [ih]; grind
      · simp only [↓reduceIte]; rw [ih, rpow_add]

private theorem prodFin_mask_const_ge : {D : Nat} → (S : Fin D → Bool) → (v : Fin D → Rat) →
    (c : Rat) → 0 ≤ c → (∀ j, S j = true → c ≤ v j) →
    rpow c (countTrue S) ≤ prodFin (fun j => if S j then v j else 1)
  | 0, _, _, _, _, _ => by simp [countTrue, sumNatFin, rpow, prodFin]
  | n + 1, S, v, c, hc, hv => by
      have ih := prodFin_mask_const_ge (D := n) (fun i => S i.succ) (fun i => v i.succ) c hc
        (fun i hi => hv i.succ hi)
      have hcnt : countTrue S = (if S 0 then 1 else 0) + countTrue (fun i => S i.succ) := by
        simp [countTrue, sumNatFin]
      rw [hcnt]
      simp only [prodFin]
      cases hS0 : S 0
      · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]; grind
      · simp only [↓reduceIte]
        rw [Nat.add_comm, rpow_add]
        simp only [rpow]
        have hv0 : c ≤ v 0 := hv 0 hS0
        have hcp : 0 ≤ rpow c (countTrue (fun i => S i.succ)) := rpow_nonneg hc _
        have h1 : rpow c (countTrue (fun i => S i.succ)) * c ≤
            rpow c (countTrue (fun i => S i.succ)) * v 0 := by
          have := Rat.mul_nonneg hcp (b := v 0 - c) (by grind)
          grind
        have h2 : v 0 * rpow c (countTrue (fun i => S i.succ)) ≤
            v 0 * prodFin (fun i => if S i.succ then v i.succ else 1) := by
          have := Rat.mul_nonneg (a := v 0) (b := prodFin (fun i => if S i.succ then v i.succ else 1) -
            rpow c (countTrue (fun i => S i.succ))) (by grind) (by grind)
          grind
        grind

private theorem sumNatFinMask_le : {D : Nat} → (S : Fin D → Bool) → (b : Fin D → Nat) →
    sumNatFinMask S b ≤ sumNatFin b
  | 0, _, _ => by simp [sumNatFinMask, sumNatFin]
  | n + 1, S, b => by
      have ih := sumNatFinMask_le (D := n) (fun i => S i.succ) (fun i => b i.succ)
      unfold sumNatFinMask at ih ⊢
      simp only [sumNatFin]
      cases hS0 : S 0
      · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]; exact Nat.le_trans ih (Nat.le_add_left _ _)
      · simp only [↓reduceIte]; exact Nat.add_le_add_left ih (b 0)

theorem thm_g1_q4_adaptive_bulk_lb_impossibility :
    (∀ {D : Nat} (S : Fin D → Bool) (v : Fin D → Rat) (b : Fin D → Nat) (v_bulk E : Rat),
      0 < v_bulk → 0 < E → (∀ j, 0 ≤ v j) →
      (∀ j, S j = true → v_bulk ≤ v j) →
      adaptiveResidualEnergy v b ≤ E →
      rpow ((countTrue S : Rat) * v_bulk) (countTrue S) ≤
        rpow E (countTrue S) * rpow 4 (sumNatFinMask S b)) ∧
    (∀ (b : Fin 8 → Nat),
      let v : Fin 8 → Rat := fun j => if j.val < 6 then 1 else 64
      sumNatFin b ≤ 16 →
      (1 : Rat) / 8 < adaptiveResidualEnergy v b) := by
  have hbulk : ∀ {D : Nat} (S : Fin D → Bool) (v : Fin D → Rat) (b : Fin D → Nat) (v_bulk E : Rat),
      0 < v_bulk → 0 < E → (∀ j, 0 ≤ v j) →
      (∀ j, S j = true → v_bulk ≤ v j) →
      adaptiveResidualEnergy v b ≤ E →
      rpow ((countTrue S : Rat) * v_bulk) (countTrue S) ≤
        rpow E (countTrue S) * rpow 4 (sumNatFinMask S b) := by
    intro D S v b v_bulk E hvb hE hv hvS hres
    let a : Fin D → Rat := fun j => v j / rpow 4 (b j)
    have ha_nn : ∀ j, 0 ≤ a j := fun j => rat_div_nonneg (hv j) (rpow_pos (by grind) (b j))
    have ham := am_gm_list (extractMask S a) (extractMask_nonneg S a ha_nn)
    rw [extractMask_length, extractMask_sum, extractMask_prod] at ham
    have hsum_le : sumFin (fun j => if S j then a j else 0) ≤ E := by
      have h1 : sumFin (fun j => if S j then a j else 0) ≤ adaptiveResidualEnergy v b := by
        unfold adaptiveResidualEnergy
        apply sumFin_le_sumFin
        intro j
        cases S j <;> simp [a, ha_nn j]
      grind
    have hsum_nn : 0 ≤ sumFin (fun j => if S j then a j else 0) :=
      sumFin_nonneg (fun j => by cases S j <;> simp [ha_nn j])
    have hpow_le : rpow (sumFin (fun j => if S j then a j else 0)) (countTrue S) ≤ rpow E (countTrue S) :=
      rpow_mono_base hsum_nn hsum_le (countTrue S)
    have hprod_div : prodFin (fun j => if S j then a j else 1) =
        prodFin (fun j => if S j then v j else 1) / rpow 4 (sumNatFinMask S b) := by
      have hden_ne : ∀ j : Fin D, (if S j then rpow 4 (b j) else (1 : Rat)) ≠ 0 := by
        intro j; cases S j <;> simp
        have := rpow_pos (x := (4 : Rat)) (by grind) (b j); grind
      have hcongr : prodFin (fun j => if S j then a j else 1) =
          prodFin (fun j => (if S j then v j else 1) / (if S j then rpow 4 (b j) else 1)) := by
        apply prodFin_congr
        intro j
        cases hSj : S j
        · simp only [Bool.false_eq_true, ↓reduceIte]; decide +kernel
        · simp only [↓reduceIte, a]
      rw [hcongr, prodFin_div _ _ hden_ne, prodFin_mask_rpow_four]
    have hvb_le : rpow v_bulk (countTrue S) ≤ prodFin (fun j => if S j then v j else 1) :=
      prodFin_mask_const_ge S v v_bulk (by grind) hvS
    have h4pos : 0 < rpow 4 (sumNatFinMask S b) := rpow_pos (by grind) _
    rw [rpow_mul_distrib]
    have hcnt_nn : (0 : Rat) ≤ (countTrue S : Rat) := by grind
    have h1 : rpow (countTrue S : Rat) (countTrue S) * rpow v_bulk (countTrue S) ≤
        rpow (countTrue S : Rat) (countTrue S) * prodFin (fun j => if S j then v j else 1) := by
      have h := Rat.mul_nonneg (rpow_nonneg hcnt_nn (countTrue S))
        (b := prodFin (fun j => if S j then v j else 1) - rpow v_bulk (countTrue S)) (by grind)
      grind
    have h2 : rpow (countTrue S : Rat) (countTrue S) * prodFin (fun j => if S j then v j else 1) ≤
        rpow E (countTrue S) * rpow 4 (sumNatFinMask S b) := by
      rw [← rat_div_le_iff h4pos]
      have hre : (rpow (countTrue S : Rat) (countTrue S) * prodFin (fun j => if S j then v j else 1)) /
          rpow 4 (sumNatFinMask S b) =
          rpow (countTrue S : Rat) (countTrue S) * prodFin (fun j => if S j then a j else 1) := by
        rw [hprod_div, Rat.div_def, Rat.div_def]; grind
      rw [hre]
      exact Rat.le_trans ham hpow_le
    exact Rat.le_trans h1 h2
  refine ⟨hbulk, ?_⟩
  intro b v hb
  let S : Fin 8 → Bool := fun j => decide (j.val < 6)
  apply Classical.byContradiction
  intro hle
  have hle' : adaptiveResidualEnergy v b ≤ (1 : Rat) / 8 := by grind
  have hcnt : countTrue S = 6 := by decide
  have hmask_le : sumNatFinMask S b ≤ 16 := Nat.le_trans (sumNatFinMask_le S b) hb
  have hlb := hbulk S v b 1 ((1 : Rat) / 8) (by grind) (by grind)
    (fun j => by dsimp only [v]; split <;> grind)
    (fun j hj => by dsimp only [S, v] at hj ⊢; simp at hj; simp [hj])
    hle'
  rw [hcnt] at hlb
  have h4le : rpow 4 (sumNatFinMask S b) ≤ rpow 4 16 := rpow_four_mono hmask_le
  have hnum : rpow ((1 : Rat) / 8) 6 * rpow 4 16 < rpow ((6 : Rat) * 1) 6 := by decide +kernel
  have hstep : rpow ((1 : Rat) / 8) 6 * rpow 4 (sumNatFinMask S b) ≤
      rpow ((1 : Rat) / 8) 6 * rpow 4 16 := by
    have h := Rat.mul_nonneg (rpow_nonneg (x := (1 : Rat) / 8) (by grind) 6)
      (b := rpow 4 16 - rpow 4 (sumNatFinMask S b)) (by grind)
    grind
  grind

/-! ## Group 2 (`W3-11B + P9A-2`): 2D M-RoPE Sign-Inversion, `VarB1` Shear, Clamping & Hard-Nyquist -/

theorem thm_g2_mrope_vertical_sign_inversion_alpha_crit :
    (∀ ω0 θ_crit α : Rat, 0 < ω0 → 0 < θ_crit →
      (θ_crit < ω0 * α ↔ θ_crit / ω0 < α)) ∧
    (rpow ((3927 : Rat) / 2500) 32 < rpow ((13 : Rat) / 5) 32 * ((1 : Rat) / (10 ^ 7 : Nat))) ∧
    (rpow ((129 : Rat) / 50) 32 * ((1 : Rat) / (10 ^ 7 : Nat)) < rpow ((15707 : Rat) / 10000) 32) ∧
    (∀ α : Rat, (13 : Rat) / 5 ≤ α →
      rpow ((3927 : Rat) / 2500) 32 < rpow α 32 * ((1 : Rat) / (10 ^ 7 : Nat))) := by
  have hhi : rpow ((3927 : Rat) / 2500) 32 < rpow ((13 : Rat) / 5) 32 * ((1 : Rat) / (10 ^ 7 : Nat)) := by
    decide +kernel
  have hlo : rpow ((129 : Rat) / 50) 32 * ((1 : Rat) / (10 ^ 7 : Nat)) < rpow ((15707 : Rat) / 10000) 32 := by
    decide +kernel
  refine ⟨?_, hhi, hlo, ?_⟩
  · intro ω0 θ_crit α hω hθ
    rw [Rat.mul_comm ω0 α, ← rat_div_lt_iff hω]
  · intro α hα
    have hmono : rpow ((13 : Rat) / 5) 32 ≤ rpow α 32 := rpow_mono_base (by grind) hα 32
    have hm : rpow ((13 : Rat) / 5) 32 * ((1 : Rat) / (10 ^ 7 : Nat)) ≤
        rpow α 32 * ((1 : Rat) / (10 ^ 7 : Nat)) := by
      have h := Rat.mul_nonneg (a := rpow α 32 - rpow ((13 : Rat) / 5) 32)
        (b := (1 : Rat) / (10 ^ 7 : Nat)) (by grind) (by decide +kernel)
      grind
    grind

theorem thm_g2_varb1_repaired_column_shear_and_naive_ce :
    (∀ g_h1 g_w1 g_w2 sep u : Rat,
      0 < g_h1 → 0 < g_w1 → 0 < g_w2 → 0 ≤ sep → 0 ≤ u → u ≤ 1 →
      rmin g_w1 g_w2 + sep ≤ varB1Shear g_h1 g_w1 g_w2 sep u ∧
      0 < varB1Shear g_h1 g_w1 g_w2 sep u) ∧
    (∀ g_h1 g_w1 g_w2 sep : Rat,
      g_h1 ≤ g_w1 → g_w2 < g_w1 →
      varB1Shear g_h1 g_w1 g_w2 sep 1 = rmin g_w1 g_w2 + sep ∧
      varB1Shear g_h1 g_w1 g_w2 sep 1 < g_w1 + sep) ∧
    (varB1Shear 10 20 8 0 1 = 8 ∧ varB1Shear 10 20 8 0 1 < 20) := by
  refine ⟨?_, ?_, by decide +kernel⟩
  · intro g_h1 g_w1 g_w2 sep u hh1 hw1 hw2 hsep hu0 hu1
    have hmax : g_w1 ≤ rmax g_h1 g_w1 := by unfold rmax; split <;> grind
    have hconv : rmin g_w1 g_w2 ≤ g_w1 + u * (g_w2 - g_w1) := by
      unfold rmin
      by_cases h : g_w1 ≤ g_w2
      · simp only [h, ↓reduceIte]
        have hm := Rat.mul_nonneg hu0 (b := g_w2 - g_w1) (by grind)
        grind
      · simp only [h, ↓reduceIte]
        have hm := Rat.mul_nonneg (a := 1 - u) (b := g_w1 - g_w2) (by grind) (by grind)
        grind
    have hmin_pos : 0 < rmin g_w1 g_w2 := by unfold rmin; split <;> grind
    unfold varB1Shear
    grind
  · intro g_h1 g_w1 g_w2 sep hle hlt
    unfold varB1Shear rmax rmin
    have h1 : g_h1 ≤ g_w1 := hle
    have h2 : ¬ (g_w1 ≤ g_w2) := by grind
    simp [h1, h2]
    grind

private theorem geomSum_identity (q : Rat) : ∀ n : Nat, (1 - q) * geomSum q n = 1 - rpow q n
  | 0 => by simp [geomSum, rpow]; grind
  | n + 1 => by
      simp only [geomSum, rpow]
      have ih := geomSum_identity q n
      calc (1 - q) * (1 + q * geomSum q n)
          = (1 - q) + q * ((1 - q) * geomSum q n) := by grind
        _ = (1 - q) + q * (1 - rpow q n) := by rw [ih]
        _ = 1 - q * rpow q n := by grind

private theorem geomSum_nonneg {q : Rat} (hq : 0 ≤ q) : ∀ n : Nat, 0 ≤ geomSum q n
  | 0 => by simp [geomSum]
  | n + 1 => by
      simp only [geomSum]
      have := Rat.mul_nonneg hq (geomSum_nonneg hq n)
      grind

private theorem geomSum_pos {q : Rat} (hq : 0 ≤ q) : ∀ {n : Nat}, 0 < n → 0 < geomSum q n
  | 0, h => absurd h (Nat.lt_irrefl 0)
  | n + 1, _ => by
      simp only [geomSum]
      have := Rat.mul_nonneg hq (geomSum_nonneg hq n)
      grind

theorem thm_g2_mrope_clamping_curvature_catch22 :
    (∀ (q : Rat) (n : Nat), (1 - q) * geomSum q n = 1 - rpow q n) ∧
    (∀ (q : Rat) (M m : Nat),
      0 < q → q < 1 → 0 < m → m < M →
      0 < clampedCurvatureFrac q M m ∧
      clampedCurvatureFrac q M m < rpow q m ∧
      (1 : Rat) / rpow q m < (1 : Rat) / clampedCurvatureFrac q M m) ∧
    (rpow 20 16 < (10 ^ 21 : Nat) ∧ rpow 421 8 < (10 ^ 21 : Nat)) ∧
    (∀ q : Rat, 0 < q → q ≤ (1 : Rat) / 20 → q * q ≤ (1 : Rat) / 421 →
      clampedCurvatureFrac q 11 1 < (1 : Rat) / 20 ∧
      clampedCurvatureFrac q 11 2 < (1 : Rat) / 417 ∧
      (9976 : Rat) / 10000 < 1 - clampedCurvatureFrac q 11 2 ∧
      clampedCurvatureFrac q 11 4 < (1 : Rat) / 160000) := by
  have hfrac_lt : ∀ (q : Rat) (M m : Nat),
      0 < q → q < 1 → 0 < m → m < M →
      0 < clampedCurvatureFrac q M m ∧
      clampedCurvatureFrac q M m < rpow q m ∧
      (1 : Rat) / rpow q m < (1 : Rat) / clampedCurvatureFrac q M m := by
    intro q M m hq0 hq1 hm0 hmM
    have hMpos : 0 < M := by omega
    have hMmpos : 0 < M - m := by omega
    have hgsM : 0 < geomSum q M := geomSum_pos (by grind) hMpos
    have hgsMm : 0 < geomSum q (M - m) := geomSum_pos (by grind) hMmpos
    have hqm_pos : 0 < rpow q m := rpow_pos hq0 m
    have hcf_pos : 0 < clampedCurvatureFrac q M m :=
      rat_div_pos (Rat.mul_pos hqm_pos hgsMm) hgsM
    have hgs_lt : geomSum q (M - m) < geomSum q M := by
      have h1 := geomSum_identity q (M - m)
      have h2 := geomSum_identity q M
      have hqM : rpow q M = rpow q (M - m) * rpow q m := by
        rw [← rpow_add]; congr 1; omega
      have hpow_lt : rpow q M < rpow q (M - m) := by
        rw [hqM]
        have hlt1 := rpow_lt_one hq0 hq1 hm0
        have hp := rpow_pos hq0 (M - m)
        have hm := Rat.mul_pos hp (b := 1 - rpow q m) (by grind)
        grind
      have h1q : 0 < 1 - q := by grind
      have hdiff : (1 - q) * (geomSum q M - geomSum q (M - m)) = rpow q (M - m) - rpow q M := by
        grind
      apply Classical.byContradiction
      intro hge
      have hle : geomSum q M - geomSum q (M - m) ≤ 0 := by grind
      have hprod : (1 - q) * (geomSum q M - geomSum q (M - m)) ≤ 0 := by
        have := Rat.mul_nonneg (a := 1 - q) (b := -(geomSum q M - geomSum q (M - m))) (by grind) (by grind)
        grind
      grind
    have hcf_lt : clampedCurvatureFrac q M m < rpow q m := by
      unfold clampedCurvatureFrac
      rw [rat_div_lt_iff hgsM]
      have hm := Rat.mul_pos hqm_pos (b := geomSum q M - geomSum q (M - m)) (by grind)
      grind
    have hinv_lt : (1 : Rat) / rpow q m < (1 : Rat) / clampedCurvatureFrac q M m := by
      have hprod := Rat.mul_pos hqm_pos hcf_pos
      have hd1 : (1 : Rat) / rpow q m * (rpow q m * clampedCurvatureFrac q M m) =
          clampedCurvatureFrac q M m := by
        have hcan := rat_div_mul_cancel (a := rpow q m) (b := 1) (by grind)
        calc (1 : Rat) / rpow q m * (rpow q m * clampedCurvatureFrac q M m)
            = ((1 : Rat) / rpow q m * rpow q m) * clampedCurvatureFrac q M m := by grind
          _ = 1 * clampedCurvatureFrac q M m := by rw [hcan]
          _ = clampedCurvatureFrac q M m := by grind
      have hd2 : (1 : Rat) / clampedCurvatureFrac q M m * (rpow q m * clampedCurvatureFrac q M m) =
          rpow q m := by
        have hcan := rat_div_mul_cancel (a := clampedCurvatureFrac q M m) (b := 1) (by grind)
        calc (1 : Rat) / clampedCurvatureFrac q M m * (rpow q m * clampedCurvatureFrac q M m)
            = ((1 : Rat) / clampedCurvatureFrac q M m * clampedCurvatureFrac q M m) * rpow q m := by grind
          _ = 1 * rpow q m := by rw [hcan]
          _ = rpow q m := by grind
      apply Classical.byContradiction
      intro hnot
      have hle : (1 : Rat) / clampedCurvatureFrac q M m ≤ (1 : Rat) / rpow q m := by grind
      have hm := Rat.mul_nonneg (a := (1 : Rat) / rpow q m - (1 : Rat) / clampedCurvatureFrac q M m)
        (b := rpow q m * clampedCurvatureFrac q M m) (by grind) (by grind)
      grind
    exact ⟨hcf_pos, hcf_lt, hinv_lt⟩
  refine ⟨geomSum_identity, hfrac_lt, by decide +kernel, ?_⟩
  intro q hq0 hq20 hq2
  have hq1 : q < 1 := by grind
  have h1 := (hfrac_lt q 11 1 hq0 hq1 (by decide) (by decide)).2.1
  have h2 := (hfrac_lt q 11 2 hq0 hq1 (by decide) (by decide)).2.1
  have h4 := (hfrac_lt q 11 4 hq0 hq1 (by decide) (by decide)).2.1
  have hr1 : rpow q 1 = q := by simp [rpow]
  have hr2 : rpow q 2 = q * q := by simp [rpow]
  have hr4 : rpow q 4 ≤ rpow ((1 : Rat) / 20) 4 := rpow_mono_base (by grind) hq20 4
  have h160k : rpow ((1 : Rat) / 20) 4 = (1 : Rat) / 160000 := by decide +kernel
  have h417 : (1 : Rat) / 421 < (1 : Rat) / 417 := by decide +kernel
  have h9976 : (9976 : Rat) / 10000 < 1 - (1 : Rat) / 417 := by decide +kernel
  grind

theorem thm_g2_hard_nyquist_step_utility_vs_smooth_kkt :
    (∀ v h h_nyq s_min s : Rat,
      0 < h → 0 < h_nyq → 0 < s_min → s_min ≤ s → s_min ≤ h_nyq / h →
      hardNyquistUtil v h h_nyq (snapNyquistScale h h_nyq s_min s) = hardNyquistUtil v h h_nyq s ∧
      snapNyquistScale h h_nyq s_min s ≤ s ∧
      ((s_min < s ∧ s * h < h_nyq) ∨ h_nyq < s * h →
        snapNyquistScale h h_nyq s_min s < s)) ∧
    (∀ {K : Nat} (A v h : Fin K → Rat) (h_nyq P_max c : Rat),
      0 < h_nyq → 0 < P_max → 0 ≤ c →
      (∀ k, 0 < A k ∧ 0 < v k ∧ 0 < h k) →
      let s_smooth : Fin K → Rat := fun k => c / h k
      totalPixelCost A s_smooth = P_max →
      P_max < totalPixelCost A (fun k => h_nyq / h k) →
      totalHardNyquistUtil v h h_nyq s_smooth = 0) ∧
    (let A : Fin 2 → Rat := fun k => if k.val = 0 then 4 else 3
     let v : Fin 2 → Rat := fun k => if k.val = 0 then 100 else 1
     let h : Fin 2 → Rat := fun k => if k.val = 0 then 2 else 1
     let h_nyq : Rat := 2
     let P_max : Rat := 4
     let s_smooth : Fin 2 → Rat := fun k => (1 : Rat) / h k
     let s_disc : Fin 2 → Rat := fun k => if k.val = 0 then 1 else 0
     totalPixelCost A s_smooth = P_max ∧
     totalHardNyquistUtil v h h_nyq s_smooth = 0 ∧
     totalPixelCost A s_disc = P_max ∧
     totalHardNyquistUtil v h h_nyq s_disc = 100) := by
  refine ⟨?_, ?_, by decide +kernel⟩
  · intro v h h_nyq s_min s hh hnyq hsmin hle hmin_nyq
    have hcan : (h_nyq / h) * h = h_nyq := rat_div_mul_cancel (by grind)
    unfold snapNyquistScale hardNyquistUtil
    by_cases hc : h_nyq ≤ s * h
    · have hrefl : h_nyq ≤ h_nyq := Rat.le_refl
      simp only [hc, ↓reduceIte, hcan, hrefl]
      have hdiv_le : h_nyq / h ≤ s := (rat_div_le_iff hh).mpr hc
      refine ⟨trivial, hdiv_le, ?_⟩
      intro hor
      cases hor with
      | inl h1 => grind
      | inr h2 => exact (rat_div_lt_iff hh).mpr h2
    · simp only [hc, ↓reduceIte]
      have hsm_le : s_min * h ≤ h_nyq := (rat_le_div_iff hh).mp hmin_nyq
      have hsm_lt : ¬ (h_nyq ≤ s_min * h) := by
        have h1 : s_min * h ≤ s * h := by
          have := Rat.mul_nonneg (a := s - s_min) (b := h) (by grind) (by grind)
          grind
        grind
      simp only [hsm_lt, ↓reduceIte]
      refine ⟨trivial, hle, ?_⟩
      intro hor
      cases hor with
      | inl h1 => exact h1.1
      | inr h2 => grind
  · intro K A v h h_nyq P_max c hnyq hP hc hall s_smooth hcost hdef
    have hc_lt : c < h_nyq := by
      apply Classical.byContradiction
      intro hge
      have hle : h_nyq ≤ c := by grind
      have hcost_ge : totalPixelCost A (fun k => h_nyq / h k) ≤ totalPixelCost A s_smooth := by
        unfold totalPixelCost s_smooth
        apply sumFin_le_sumFin
        intro k
        have hAk : 0 < A k := (hall k).1
        have hhk : 0 < h k := (hall k).2.2
        have hq1 : h_nyq / h k ≤ c / h k := by
          rw [rat_div_le_iff hhk, rat_div_mul_cancel (by grind)]; exact hle
        have hq0 : 0 ≤ h_nyq / h k := rat_div_nonneg (by grind) hhk
        have hsq : (h_nyq / h k) * (h_nyq / h k) ≤ (c / h k) * (c / h k) := by
          have hm1 := Rat.mul_nonneg (a := c / h k - h_nyq / h k) (b := c / h k + h_nyq / h k)
            (by grind) (by grind)
          grind
        have hm := Rat.mul_nonneg (a := A k) (b := (c / h k) * (c / h k) - (h_nyq / h k) * (h_nyq / h k))
          (by grind) (by grind)
        grind
      grind
    unfold totalHardNyquistUtil
    rw [sumFin_congr (g := fun _ => (0 : Rat)) ?_, sumFin_const_zero]
    intro k
    unfold hardNyquistUtil s_smooth
    have hhk : h k ≠ 0 := by have := (hall k).2.2; grind
    rw [rat_div_mul_cancel hhk]
    have hnot : ¬ (h_nyq ≤ c) := by grind
    simp [hnot]

/-! ## Group 3 (`W3-5A`): Top-`K` Superlevel Closure Trie & Distinct-Sibling Guard -/

private theorem sumNatFin_congr : {n : Nat} → {a b : Fin n → Nat} →
    (∀ i, a i = b i) → sumNatFin a = sumNatFin b
  | 0, _, _, _ => rfl
  | n + 1, _, _, hab => by
      simp only [sumNatFin, hab 0, sumNatFin_congr (n := n) (fun i => hab i.succ)]

private theorem sumNatFin_add : {n : Nat} → (a b : Fin n → Nat) →
    sumNatFin (fun i => a i + b i) = sumNatFin a + sumNatFin b
  | 0, _, _ => rfl
  | n + 1, a, b => by
      simp only [sumNatFin, sumNatFin_add (n := n)]
      omega

private theorem sumNatFin_update : {n : Nat} → (f : Fin n → Nat) → (t : Fin n) → (v : Nat) →
    sumNatFin (fun i => if i = t then v else f i) + f t = sumNatFin f + v
  | 0, _, t, _ => Fin.elim0 t
  | n + 1, f, t, v => by
      cases t using Fin.cases with
      | zero =>
          simp only [sumNatFin, ↓reduceIte]
          have htail : sumNatFin (fun i : Fin n => if i.succ = 0 then v else f i.succ) =
              sumNatFin (fun i : Fin n => f i.succ) :=
            sumNatFin_congr (fun i => by simp [Fin.succ_ne_zero])
          omega
      | succ t' =>
          simp only [sumNatFin]
          have h0ne : (0 : Fin (n + 1)) ≠ t'.succ := Ne.symm (Fin.succ_ne_zero t')
          simp only [h0ne, ↓reduceIte]
          have htail : sumNatFin (fun i : Fin n => if i.succ = t'.succ then v else f i.succ) =
              sumNatFin (fun i : Fin n => if i = t' then v else f i.succ) :=
            sumNatFin_congr (fun i => by
              by_cases h : i = t'
              · subst h; simp
              · have hs : i.succ ≠ t'.succ := fun hs => h (Fin.succ_inj.mp hs)
                simp [h, hs])
          have ih := sumNatFin_update (fun i : Fin n => f i.succ) t' v
          omega

private theorem sumNatFin_swap0 {n : Nat} (f : Fin (n + 1) → Nat) (j0 : Fin (n + 1)) :
    sumNatFin (fun i => f (if i = 0 then j0 else if i = j0 then 0 else i)) = sumNatFin f := by
  by_cases hj : j0 = 0
  · subst hj
    exact sumNatFin_congr (fun i => by by_cases h : i = 0 <;> simp [h])
  · have hpos : 0 < j0.val := by
      apply Classical.byContradiction
      intro hle
      apply hj
      apply Fin.ext
      simp only [Fin.val_zero]
      omega
    let k0 : Fin n := ⟨j0.val - 1, by have := j0.isLt; omega⟩
    have hjk : k0.succ = j0 := Fin.ext (by simp [k0]; omega)
    simp only [sumNatFin, ↓reduceIte]
    have htail : sumNatFin (fun i : Fin n =>
          f (if i.succ = 0 then j0 else if i.succ = j0 then 0 else i.succ)) =
        sumNatFin (fun i : Fin n => if i = k0 then f 0 else f i.succ) := by
      apply sumNatFin_congr
      intro i
      have hne0 : i.succ ≠ 0 := Fin.succ_ne_zero i
      simp only [hne0, ↓reduceIte]
      by_cases hi : i = k0
      · subst hi; simp [hjk]
      · have hs : i.succ ≠ j0 := by rw [← hjk]; intro hs; exact hi (Fin.succ_inj.mp hs)
        simp [hi, hs]
    rw [htail]
    have hupd := sumNatFin_update (fun i : Fin n => f i.succ) k0 (f 0)
    have hfk : f k0.succ = f j0 := by rw [hjk]
    omega

private theorem sumNatFin_bijection : {n : Nat} → (f : Fin n → Nat) →
    (g h : Fin n → Fin n) → (∀ i, h (g i) = i) → (∀ i, g (h i) = i) →
    sumNatFin f = sumNatFin (fun i => f (g i))
  | 0, _, _, _, _, _ => rfl
  | m + 1, f, g, h, hhg, hgh => by
      let j0 : Fin (m + 1) := h 0
      let sw : Fin (m + 1) → Fin (m + 1) := fun x =>
        if x = 0 then j0 else if x = j0 then 0 else x
      have hsw_inv : ∀ x, sw (sw x) = x := by
        intro x; dsimp only [sw]
        by_cases hx0 : x = 0
        · subst hx0; by_cases hj : j0 = 0 <;> simp [hj]
        · by_cases hxj : x = j0
          · subst hxj; simp [hx0]
          · simp [hx0, hxj]
      let g' : Fin (m + 1) → Fin (m + 1) := fun x => g (sw x)
      let h' : Fin (m + 1) → Fin (m + 1) := fun y => sw (h y)
      have hg'0 : g' 0 = 0 := by
        dsimp only [g', sw, j0]; simp [hgh 0]
      have hh'0 : h' 0 = 0 := by
        dsimp only [h', sw, j0]
        by_cases hj : h 0 = 0 <;> simp [hj]
      have hhg' : ∀ x, h' (g' x) = x := by
        intro x; dsimp only [g', h']; rw [hhg, hsw_inv]
      have hgh' : ∀ y, g' (h' y) = y := by
        intro y; dsimp only [g', h']; rw [hsw_inv, hgh]
      have hg'_pos : ∀ i : Fin m, 0 < (g' i.succ).val := by
        intro i
        apply Classical.byContradiction
        intro hle
        have hval : (g' i.succ).val = 0 := by omega
        have hz : g' i.succ = 0 := Fin.ext hval
        have := congrArg h' hz
        rw [hhg', hh'0] at this
        exact absurd this (Fin.succ_ne_zero i)
      have hh'_pos : ∀ i : Fin m, 0 < (h' i.succ).val := by
        intro i
        apply Classical.byContradiction
        intro hle
        have hval : (h' i.succ).val = 0 := by omega
        have hz : h' i.succ = 0 := Fin.ext hval
        have := congrArg g' hz
        rw [hgh', hg'0] at this
        exact absurd this (Fin.succ_ne_zero i)
      let g_sub : Fin m → Fin m := fun i => ⟨(g' i.succ).val - 1, by
        have := (g' i.succ).isLt; have := hg'_pos i; omega⟩
      let h_sub : Fin m → Fin m := fun i => ⟨(h' i.succ).val - 1, by
        have := (h' i.succ).isLt; have := hh'_pos i; omega⟩
      have hg_succ : ∀ i : Fin m, (g_sub i).succ = g' i.succ := fun i =>
        Fin.ext (by simp [g_sub]; have := hg'_pos i; omega)
      have hh_succ : ∀ i : Fin m, (h_sub i).succ = h' i.succ := fun i =>
        Fin.ext (by simp [h_sub]; have := hh'_pos i; omega)
      have ih := sumNatFin_bijection (n := m) (fun i => f i.succ) g_sub h_sub
        (fun i => Fin.succ_inj.mp (by rw [hh_succ, hg_succ, hhg']))
        (fun i => Fin.succ_inj.mp (by rw [hg_succ, hh_succ, hgh']))
      have hstep : sumNatFin f = sumNatFin (fun i => f (g' i)) := by
        simp only [sumNatFin, hg'0]
        have htail : sumNatFin (fun i : Fin m => f (g_sub i).succ) =
            sumNatFin (fun i : Fin m => f (g' i.succ)) :=
          sumNatFin_congr (fun i => by rw [hg_succ])
        omega
      rw [hstep]
      exact sumNatFin_swap0 (fun i => f (g i)) j0

private theorem sumNatFin_zero_of_all_zero : {n : Nat} → {f : Fin n → Nat} →
    (∀ i, f i = 0) → sumNatFin f = 0
  | 0, _, _ => rfl
  | n + 1, f, hf => by
      simp only [sumNatFin, hf 0, Nat.zero_add]
      exact sumNatFin_zero_of_all_zero (n := n) (fun i => hf i.succ)

private theorem countTrue_lt_fin : {N : Nat} → (K : Nat) → K ≤ N →
    countTrue (fun i : Fin N => decide (i.val < K)) = K
  | 0, K, hK => by
      have : K = 0 := by omega
      subst this; rfl
  | n + 1, 0, _ => by
      simp only [countTrue, sumNatFin, Nat.not_lt_zero, decide_false, Bool.false_eq_true, ↓reduceIte,
        Nat.zero_add]
      exact sumNatFin_zero_of_all_zero (fun _ => rfl)
  | n + 1, k + 1, hK => by
      simp only [countTrue, sumNatFin]
      have htail : sumNatFin (fun i : Fin n => if decide (i.succ.val < k + 1) then 1 else 0) =
          countTrue (fun i : Fin n => decide (i.val < k)) := by
        unfold countTrue
        exact sumNatFin_congr (fun i => by
          have : (i.succ.val < k + 1) ↔ (i.val < k) := by simp
          by_cases h : i.val < k <;> simp [h])
      rw [htail, countTrue_lt_fin k (by omega)]
      simp; omega

private theorem sumFin_ite_cast_countTrue {N : Nat} (p : Fin N → Bool) (c : Rat) :
    sumFin (fun u => if p u then c else 0) = (countTrue p : Rat) * c := by
  induction N with
  | zero => simp [sumFin, countTrue, sumNatFin]
  | succ m ih =>
      simp only [sumFin, countTrue, sumNatFin]
      have hr := ih (fun i => p i.succ)
      rw [hr]
      cases hp0 : p 0
      · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]; unfold countTrue; grind
      · simp only [↓reduceIte]; unfold countTrue; grind

theorem thm_g3_top_k_superlevel_closure_and_greedy_opt :
    (∀ {N : Nat} (parent : Fin N → Option (Fin N)) (q : Fin N → Rat) (τ : Rat),
      (∀ u p, parent u = some p → q u ≤ q p) →
      IsPrefixClosed parent (superlevelGe q τ) ∧
      IsPrefixClosed parent (superlevelGt q τ)) ∧
    (∀ {N K : Nat} (parent : Fin N → Option (Fin N)) (q : Fin N → Rat)
      (ord rank : Fin N → Fin N),
      (∀ i, rank (ord i) = i) →
      (∀ u, ord (rank u) = u) →
      (∀ i j : Fin N, i.val ≤ j.val → q (ord j) ≤ q (ord i)) →
      (∀ u p : Fin N, parent u = some p → (rank p).val < (rank u).val) →
      K ≤ N →
      IsPrefixClosed parent (topKMask rank K) ∧
      countTrue (topKMask rank K) = K ∧
      (∀ S : Fin N → Bool, countTrue S = K →
        subsetReward q S ≤ subsetReward q (topKMask rank K))) := by
  refine ⟨?_, ?_⟩
  · intro N parent q τ hmono
    constructor
    · intro u p hu hp
      unfold superlevelGe at hu ⊢
      simp only [decide_eq_true_eq] at hu ⊢
      have hqp := hmono u p hp
      grind
    · intro u p hu hp
      unfold superlevelGt at hu ⊢
      simp only [decide_eq_true_eq] at hu ⊢
      have hqp := hmono u p hp
      grind
  · intro N K parent q ord rank hro hor hdesc hpar hKN
    have hpc : IsPrefixClosed parent (topKMask rank K) := by
      intro u p hu hp
      unfold topKMask at hu ⊢
      simp only [decide_eq_true_eq] at hu ⊢
      have hlt := hpar u p hp
      omega
    have hcnt : countTrue (topKMask rank K) = K := by
      unfold countTrue
      rw [sumNatFin_bijection (fun u => if topKMask rank K u then 1 else 0) ord rank hro hor]
      have heq : sumNatFin (fun i => if topKMask rank K (ord i) then 1 else 0) =
          countTrue (fun i : Fin N => decide (i.val < K)) := by
        unfold countTrue topKMask
        exact sumNatFin_congr (fun i => by rw [hro i])
      rw [heq]
      exact countTrue_lt_fin K hKN
    refine ⟨hpc, hcnt, ?_⟩
    intro S hScnt
    by_cases hK0 : K = 0
    · subst hK0
      have hSfalse : ∀ u : Fin N, S u = false := by
        intro u
        apply Classical.byContradiction
        intro hne
        have htrue : S u = true := by cases h : S u <;> simp_all
        have h1 : 1 ≤ countTrue S := by
          unfold countTrue at *
          have hle : ∀ {n : Nat} (f : Fin n → Nat) (j : Fin n), f j ≤ sumNatFin f := by
            intro n
            induction n with
            | zero => intro _ j; exact Fin.elim0 j
            | succ m ih =>
                intro f j
                cases j using Fin.cases with
                | zero => simp [sumNatFin]
                | succ r =>
                    simp only [sumNatFin]
                    have := ih (fun i => f i.succ) r
                    omega
          have := hle (fun i => if S i then 1 else 0) u
          simp [htrue] at this
          exact this
        omega
      have hzeroS : subsetReward q S = 0 := by
        unfold subsetReward
        rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun u => by simp [hSfalse u]), sumFin_const_zero]
      have hzeroT : subsetReward q (topKMask rank 0) = 0 := by
        unfold subsetReward topKMask
        rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun u => by simp), sumFin_const_zero]
      rw [hzeroS, hzeroT]
      exact Rat.le_refl
    · have hKpos : 0 < K := by omega
      let kLast : Fin N := ⟨K - 1, by omega⟩
      let τ : Rat := q (ord kLast)
      let T : Fin N → Bool := topKMask rank K
      let Tonly : Fin N → Bool := fun u => T u && !S u
      let Sonly : Fin N → Bool := fun u => S u && !T u
      have hcnt_eq : countTrue Tonly = countTrue Sonly := by
        have hTsplit : countTrue T = countTrue Tonly + countTrue (fun u => T u && S u) := by
          unfold countTrue
          rw [← sumNatFin_add]
          exact sumNatFin_congr (fun u => by
            cases h1 : T u <;> cases h2 : S u <;> simp [Tonly, h1, h2])
        have hSsplit : countTrue S = countTrue Sonly + countTrue (fun u => T u && S u) := by
          unfold countTrue
          rw [← sumNatFin_add]
          exact sumNatFin_congr (fun u => by
            cases h1 : T u <;> cases h2 : S u <;> simp [Sonly, h1, h2])
        have hTcnt : countTrue T = K := hcnt
        omega
      have hdiff : subsetReward q T - subsetReward q S =
          sumFin (fun u => if Tonly u then q u else 0) -
            sumFin (fun u => if Sonly u then q u else 0) := by
        unfold subsetReward
        rw [← sumFin_sub, ← sumFin_sub]
        apply sumFin_congr
        intro u
        cases hTu : T u <;> cases hSu : S u <;> simp [Tonly, Sonly, hTu, hSu] <;> grind
      have hTge : sumFin (fun u => if Tonly u then τ else 0) ≤
          sumFin (fun u => if Tonly u then q u else 0) := by
        apply sumFin_le_sumFin
        intro u
        by_cases h : Tonly u = true
        · simp only [h, ↓reduceIte]
          have hTu : T u = true := by
            dsimp only [Tonly] at h; cases h1 : T u <;> simp_all
          dsimp only [T, topKMask] at hTu
          simp only [decide_eq_true_eq] at hTu
          have hle : (rank u).val ≤ kLast.val := by simp [kLast]; omega
          have hq := hdesc (rank u) kLast hle
          rw [hor u] at hq
          exact hq
        · simp [h]
      have hSle : sumFin (fun u => if Sonly u then q u else 0) ≤
          sumFin (fun u => if Sonly u then τ else 0) := by
        apply sumFin_le_sumFin
        intro u
        by_cases h : Sonly u = true
        · simp only [h, ↓reduceIte]
          have hTu : T u = false := by
            dsimp only [Sonly] at h; cases h1 : T u <;> simp_all
          dsimp only [T, topKMask] at hTu
          simp only [decide_eq_false_iff_not] at hTu
          have hle : kLast.val ≤ (rank u).val := by simp [kLast]; omega
          have hq := hdesc kLast (rank u) hle
          rw [hor u] at hq
          exact hq
        · simp [h]
      rw [sumFin_ite_cast_countTrue] at hTge hSle
      rw [hcnt_eq] at hTge
      grind

private theorem countTrue_le_one_of_unique : {N : Nat} → (p : Fin N → Bool) →
    (∀ u v : Fin N, p u = true → p v = true → u = v) → countTrue p ≤ 1
  | 0, _, _ => by simp [countTrue, sumNatFin]
  | n + 1, p, huniq => by
      simp only [countTrue, sumNatFin]
      cases hp0 : p 0
      · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
        exact countTrue_le_one_of_unique (N := n) (fun i => p i.succ)
          (fun u v hu hv => Fin.succ_inj.mp (huniq u.succ v.succ hu hv))
      · simp only [↓reduceIte]
        have htail0 : sumNatFin (fun i : Fin n => if p i.succ then 1 else 0) = 0 := by
          apply sumNatFin_zero_of_all_zero
          intro i
          have hf : p i.succ = false := by
            apply Classical.byContradiction
            intro hne
            have ht : p i.succ = true := by cases h : p i.succ <;> simp_all
            have heq := huniq i.succ 0 ht hp0
            exact absurd heq (Fin.succ_ne_zero i)
          simp [hf]
        omega

theorem thm_g3_distinct_sibling_guard_and_duplicate_ce :
    (∀ {N : Nat} (path : Fin N → List Nat) (d : Nat) (ω : List Nat),
      (∀ u v : Fin N, (path u).length = d → (path v).length = d → path u = path v → u = v) →
      countTrue (fun u => decide ((path u).length = d) && pathMatches ω (path u)) ≤ 1) ∧
    (let pathDup : Fin 2 → List Nat := fun _ => [7]
     let qDup : Fin 2 → Rat := fun _ => (3 : Rat) / 5
     countTrue (fun u : Fin 2 => decide ((pathDup u).length = 1) && pathMatches [7] (pathDup u)) = 2 ∧
     (1 : Rat) < sumFin qDup) := by
  refine ⟨?_, by decide +kernel⟩
  intro N path d ω hinj
  apply countTrue_le_one_of_unique
  intro u v hu hv
  simp only [Bool.and_eq_true, decide_eq_true_eq, pathMatches] at hu hv
  have hpeq : path u = path v := by
    rw [← hu.2, ← hv.2, hu.1, hv.1]
  exact hinj u v hu.1 hv.1 hpeq

theorem thm_g3_undiscounted_dinkelbach_numerator_guard :
    (∀ {N : Nat} (q : Fin N → Rat) (depth : Fin N → Nat) (γ : Rat) (S : Fin N → Bool),
      0 < γ → γ < 1 → (∀ u, 0 ≤ q u) →
      discountedSubsetReward q depth γ S ≤ subsetReward q S ∧
      ((∃ u : Fin N, S u = true ∧ 1 ≤ depth u ∧ 0 < q u) →
        discountedSubsetReward q depth γ S < subsetReward q S)) ∧
    (let γ : Rat := (23 : Rat) / 25
     let q0 : Rat := 1
     let q1 : Rat := (3 : Rat) / 10
     let q2 : Rat := (1 : Rat) / 5
     let C1 : Rat := 1
     let C2 : Rat := (8 : Rat) / 7
     let R1_true : Rat := q0 + q1
     let R2_true : Rat := q0 + q1 + q2
     let R1_disc : Rat := q0 + γ * q1
     let R2_disc : Rat := q0 + γ * q1 + rpow γ 2 * q2
     R1_true / C1 < R2_true / C2 ∧
     R2_disc / C2 < R1_disc / C1) := by
  refine ⟨?_, by dsimp only [rpow]; constructor <;> grind⟩
  intro N q depth γ S hγ0 hγ1 hq
  have hle_pt : ∀ u : Fin N,
      (if S u then rpow γ (depth u) * q u else 0) ≤ (if S u then q u else 0) := by
    intro u
    cases S u
    · simp
    · simp only [↓reduceIte]
      have hpow : rpow γ (depth u) ≤ 1 := by
        cases hd : depth u with
        | zero => simp [rpow]
        | succ k => have := rpow_lt_one hγ0 hγ1 (Nat.succ_pos k); grind
      have hm := Rat.mul_nonneg (a := 1 - rpow γ (depth u)) (b := q u) (by grind) (hq u)
      grind
  refine ⟨sumFin_le_sumFin hle_pt, ?_⟩
  intro ⟨u, hSu, hdu, hqu⟩
  apply sumFin_lt_sumFin_of_exists hle_pt
  refine ⟨u, ?_⟩
  simp only [hSu, ↓reduceIte]
  have hpow : rpow γ (depth u) < 1 := rpow_lt_one hγ0 hγ1 (by omega)
  have hm := Rat.mul_pos (a := 1 - rpow γ (depth u)) (b := q u) (by grind) hqu
  grind

/-! ## Group 4 (`W3-9A`): `LogScaleIsometry` & Direct `log2_g` Bypass Half -/

private theorem gdnAbsorbedStep_isometry {d : Nat} (g β G : Rat) (k v : Fin d → Rat)
    (St : Fin d → Fin d → Rat) (hg : 0 < g) (hG : 0 < G) :
    let res := gdnAbsorbedStep g β k v G St
    0 < res.1 ∧
    (∀ i j, scaleMat res.1 res.2 i j = gdnDirectStep g β k v (scaleMat G St) i j) := by
  have hG' : 0 < g * G := Rat.mul_pos hg hG
  have hG'ne : g * G ≠ 0 := by grind
  refine ⟨hG', ?_⟩
  intro i j
  unfold gdnAbsorbedStep gdnDirectStep scaleMat
  dsimp only
  have hdot : dot (fun c => G * St i c) k = G * dot (St i) k := dot_scale_left G (St i) k
  rw [hdot]
  have hcan : (g * G) * (v i / (g * G)) = v i := rat_mul_div_cancel hG'ne
  calc (g * G) * (St i j - β * dot (St i) k * k j + β * (v i / (g * G)) * k j)
      = g * (G * St i j - β * (G * dot (St i) k) * k j) + β * ((g * G) * (v i / (g * G))) * k j := by grind
    _ = g * (G * St i j - β * (G * dot (St i) k) * k j) + β * v i * k j := by rw [hcan]

private theorem runGdnAbsorbed_isometry {d : Nat} : ∀ (tr : List (GdnInput d))
    (G0 : Rat) (St0 : Fin d → Fin d → Rat),
    0 < G0 → (∀ inp ∈ tr, 0 < inp.g) →
    let res := runGdnAbsorbed G0 St0 tr
    0 < res.1 ∧
    (∀ i j, scaleMat res.1 res.2 i j = runGdnDirect (scaleMat G0 St0) tr i j)
  | [], G0, St0, hG0, _ => ⟨hG0, fun _ _ => rfl⟩
  | inp :: rest, G0, St0, hG0, hg => by
      have hg0 : 0 < inp.g := hg inp (by simp)
      have hstep := gdnAbsorbedStep_isometry inp.g inp.β G0 inp.k inp.v St0 hg0 hG0
      have hrest := runGdnAbsorbed_isometry rest
        (gdnAbsorbedStep inp.g inp.β inp.k inp.v G0 St0).1
        (gdnAbsorbedStep inp.g inp.β inp.k inp.v G0 St0).2
        hstep.1 (fun x hx => hg x (by simp [hx]))
      have hmat_eq : scaleMat (gdnAbsorbedStep inp.g inp.β inp.k inp.v G0 St0).1
          (gdnAbsorbedStep inp.g inp.β inp.k inp.v G0 St0).2 =
          gdnDirectStep inp.g inp.β inp.k inp.v (scaleMat G0 St0) := by
        funext i j
        exact hstep.2 i j
      simp only [runGdnAbsorbed, runGdnDirect]
      rw [← hmat_eq]
      exact hrest

theorem thm_g4_log_scale_isometry_and_pow2_renorm :
    (∀ {d : Nat} (G0 : Rat) (St0 : Fin d → Fin d → Rat) (tr : List (GdnInput d)),
      0 < G0 → (∀ inp ∈ tr, 0 < inp.g) →
      let res := runGdnAbsorbed G0 St0 tr
      0 < res.1 ∧
      (∀ i j, scaleMat res.1 res.2 i j = runGdnDirect (scaleMat G0 St0) tr i j)) ∧
    (∀ {d : Nat} (G : Rat) (St : Fin d → Fin d → Rat) (m : Int) (i j : Fin d),
      0 < pow2Int m ∧
      scaleMat (G * pow2Int m) (fun r c => St r c / pow2Int m) i j = scaleMat G St i j) ∧
    (∀ {d : Nat} (g G : Rat) (k v : Fin d → Rat) (St : Fin d → Fin d → Rat) (i j : Fin d),
      0 < g → 0 < G →
      (gdnAbsorbedStep g 0 k v G St).2 i j = St i j) := by
  refine ⟨fun G0 St0 tr hG0 hg => runGdnAbsorbed_isometry tr G0 St0 hG0 hg, ?_, ?_⟩
  · intro d G St m i j
    have hp := pow2Int_pos m
    refine ⟨hp, ?_⟩
    unfold scaleMat
    have hcan : pow2Int m * (St i j / pow2Int m) = St i j := rat_mul_div_cancel (by grind)
    calc (G * pow2Int m) * (St i j / pow2Int m)
        = G * (pow2Int m * (St i j / pow2Int m)) := by grind
      _ = G * St i j := by rw [hcan]
  · intro d g G k v St i j _ _
    unfold gdnAbsorbedStep
    dsimp only
    grind

theorem thm_g4_reset_hard_flush_necessity :
    (∀ {d : Nat} (β G : Rat) (k v : Fin d → Rat) (S : Fin d → Fin d → Rat),
      let res_ok := gdnResetFlushStep β k v
      0 * G = 0 ∧
      (∀ (St' : Fin d → Fin d → Rat) (i j : Fin d), scaleMat (0 * G) St' i j = 0) ∧
      (∀ (i j : Fin d), β * v i * k j ≠ 0 →
        ¬ ∃ St' : Fin d → Fin d → Rat,
          ∀ r c, scaleMat (0 * G) St' r c = gdnDirectStep 0 β k v S r c) ∧
      res_ok.1 = 1 ∧
      (∀ i j, scaleMat res_ok.1 res_ok.2 i j = gdnDirectStep 0 β k v S i j)) ∧
    (let k : Fin 1 → Rat := fun _ => 1
     let v : Fin 1 → Rat := fun _ => 1
     let S0 : Fin 1 → Fin 1 → Rat := fun _ _ => 0
     (∀ St' : Fin 1 → Fin 1 → Rat, scaleMat (0 * 1) St' 0 0 ≠ gdnDirectStep 0 1 k v S0 0 0) ∧
     scaleMat (gdnResetFlushStep 1 k v).1 (gdnResetFlushStep 1 k v).2 0 0 =
       gdnDirectStep 0 1 k v S0 0 0) := by
  refine ⟨?_, ?_⟩
  · intro d β G k v S
    refine ⟨by grind, ?_, ?_, rfl, ?_⟩
    · intro St' i j; unfold scaleMat; grind
    · intro i j hne ⟨St', hSt⟩
      have heq := hSt i j
      unfold scaleMat gdnDirectStep at heq
      grind
    · intro i j; unfold gdnResetFlushStep gdnDirectStep scaleMat; simp; grind
  · dsimp only
    refine ⟨?_, ?_⟩
    · intro St'
      unfold scaleMat gdnDirectStep
      grind
    · unfold gdnResetFlushStep gdnDirectStep scaleMat
      grind

private theorem int_eq_of_rat_abs_lt_one {a b : Int}
    (h1 : (-1 : Rat) < (a : Rat) - (b : Rat))
    (h2 : (a : Rat) - (b : Rat) < (1 : Rat)) : a = b := by
  have h1' : ((b - 1 : Int) : Rat) < (a : Rat) := by grind
  have h2' : (a : Rat) < ((b + 1 : Int) : Rat) := by grind
  have ha : b - 1 < a := Rat.intCast_lt_intCast.mp h1'
  have hb : a < b + 1 := Rat.intCast_lt_intCast.mp h2'
  omega

private theorem rat_floor_eq_of_bounds {x : Rat} {k : Int}
    (hlo : (k : Rat) ≤ x) (hhi : x < (k : Rat) + 1) : x.floor = k := by
  have h1 : (x.floor : Rat) ≤ x := Rat.floor_le x
  have h2 : x < (((x.floor + 1 : Int) : Rat)) := Rat.lt_floor_add_one x
  have h2' : x < (x.floor : Rat) + 1 := by grind
  exact int_eq_of_rat_abs_lt_one (by grind) (by grind)

private theorem pow2Rat_eq_natCast : ∀ k : Nat, pow2Rat k = ((2 ^ k : Nat) : Rat)
  | 0 => by simp [pow2Rat, rpow]
  | k + 1 => by
      unfold pow2Rat
      simp only [rpow]
      have ih := pow2Rat_eq_natCast k
      unfold pow2Rat at ih
      rw [ih, Nat.pow_succ]
      grind

theorem thm_g4_direct_log2_g_bypass_cancellation_wall :
    (∀ (k : Nat) (η : Rat),
      1 ≤ k →
      let u : Rat := (1 : Rat) / pow2Rat k
      0 < η → η ≤ u / 2 →
      quantGrid u (1 - η) = 1 ∧
      rabs (quantGrid u (1 - η) - (1 - η)) / η = 1) ∧
    (∀ (k m : Nat),
      1 ≤ k → 1 ≤ m →
      let u : Rat := (1 : Rat) / pow2Rat k
      let η : Rat := ((2 * m - 1 : Nat) : Rat) * (u / 2)
      rabs (quantGrid u (1 - η) - (1 - η)) = u / 2 ∧
      rabs (quantGrid u (1 - η) - (1 - η)) / η = (u / 2) / η) ∧
    (∀ (u η c ε : Rat),
      0 < u → u / 2 ≤ η → η < (1 : Rat) / 2 → 0 < c → rabs ε ≤ u →
      let relRoundTrip : Rat := (u / 2) / η
      let relDirect : Rat := rabs (((-η) * c * (1 + ε)) - ((-η) * c)) / rabs ((-η) * c)
      relDirect ≤ u ∧
      u < relRoundTrip ∧
      relRoundTrip / u = (1 : Rat) / (2 * η)) ∧
    (((1 : Rat) / (2 * ((1 : Rat) / (10 ^ 7 : Nat)))) = 5000000) := by
  refine ⟨?_, ?_, ?_, by decide +kernel⟩
  · intro k η hk u hη0 hηu
    have hp : 0 < pow2Rat k := pow2Rat_pos k
    have hune : u ≠ 0 := by
      have := rat_div_pos (a := (1 : Rat)) (by grind) hp
      grind
    have hdiv_eq : (1 - η) / u = pow2Rat k - η * pow2Rat k := by
      rw [rat_div_eq_iff hune]
      have hcan : pow2Rat k * u = 1 := by
        unfold u; exact rat_mul_div_cancel (by grind)
      calc 1 - η = (1 - η) * 1 := by grind
        _ = (1 - η) * (pow2Rat k * u) := by rw [hcan]
        _ = (pow2Rat k - η * pow2Rat k) * u := by grind
    have hηp_pos : 0 < η * pow2Rat k := Rat.mul_pos hη0 hp
    have hηp_le : η * pow2Rat k ≤ (1 : Rat) / 2 := by
      have h1 : η ≤ (1 : Rat) / (2 * pow2Rat k) := by
        have hu2 : u / 2 = (1 : Rat) / (2 * pow2Rat k) := by
          unfold u
          rw [eq_comm, rat_div_eq_iff (by grind : 2 * pow2Rat k ≠ 0)]
          have hcan := rat_div_mul_cancel (a := pow2Rat k) (b := (1 : Rat)) (by grind)
          calc (1 : Rat) = 1 * 1 := by grind
            _ = ((1 : Rat) / pow2Rat k * pow2Rat k) * ((2 : Rat) / 2) := by
                  rw [hcan]; decide +kernel
            _ = (1 : Rat) / pow2Rat k / 2 * (2 * pow2Rat k) := by
                  rw [Rat.div_def, Rat.div_def, Rat.div_def]; grind
        rw [← hu2]; exact hηu
      have h2 := (rat_le_div_iff (Rat.mul_pos (by grind) hp)).mp h1
      grind
    let N : Int := ((2 ^ k : Nat) : Int)
    have hN_cast : (N : Rat) = pow2Rat k := by
      dsimp only [N]; rw [pow2Rat_eq_natCast]; grind
    have hfl : ((1 - η) / u).floor = N - 1 := by
      rw [hdiv_eq, ← hN_cast]
      apply rat_floor_eq_of_bounds <;> grind
    have hq : qRoundEven ((1 - η) / u) = N := by
      unfold qRoundEven
      dsimp only
      rw [hfl, hdiv_eq, ← hN_cast]
      have hfrac_ge : (1 : Rat) / 2 ≤ ((N : Rat) - η * (N : Rat)) - ((N - 1 : Int) : Rat) := by
        have hcast : ((N - 1 : Int) : Rat) = (N : Rat) - 1 := by grind
        rw [hcast]; grind
      have hnotlt : ¬ (((N : Rat) - η * (N : Rat)) - ((N - 1 : Int) : Rat) < (1 : Rat) / 2) := by grind
      simp only [hnotlt, ↓reduceIte]
      by_cases hgt : (1 : Rat) / 2 < ((N : Rat) - η * (N : Rat)) - ((N - 1 : Int) : Rat)
      · simp only [hgt, ↓reduceIte]; omega
      · simp only [hgt, ↓reduceIte]
        have heven : 2 ∣ 2 ^ k := by
          cases k with
          | zero => omega
          | succ m => exact ⟨2 ^ m, by rw [Nat.pow_succ]; omega⟩
        obtain ⟨r, hr⟩ := heven
        have hodd : (N - 1) % 2 ≠ 0 := by
          dsimp only [N]
          omega
        simp only [hodd, ↓reduceIte]
        omega
    have hgrid : quantGrid u (1 - η) = 1 := by
      unfold quantGrid
      rw [hq, hN_cast]
      unfold u
      exact rat_mul_div_cancel (by grind)
    refine ⟨hgrid, ?_⟩
    rw [hgrid]
    have habs : rabs (1 - (1 - η)) = η := by unfold rabs; split <;> grind
    rw [habs, rat_div_eq_iff (by grind)]
    grind
  · intro k m _ hm u η
    have hp : 0 < pow2Rat k := pow2Rat_pos k
    have hu_pos : 0 < u := rat_div_pos (a := (1 : Rat)) (by grind) hp
    have hune : u ≠ 0 := by grind
    have hcan_pu : pow2Rat k * u = 1 := by unfold u; exact rat_mul_div_cancel (by grind)
    let M : Int := ((2 ^ k : Nat) : Int) - (m : Int)
    have hM_cast : (M : Rat) = pow2Rat k - (m : Rat) := by
      dsimp only [M]
      rw [Rat.intCast_sub, pow2Rat_eq_natCast]
      rfl
    have h2m : ((2 * m - 1 : Nat) : Rat) = 2 * (m : Rat) - 1 := by
      have hle : 1 ≤ 2 * m := by omega
      have heq : (2 * m - 1) + 1 = 2 * m := by omega
      have hr : (((2 * m - 1) + 1 : Nat) : Rat) = ((2 * m : Nat) : Rat) := congrArg (fun n : Nat => (n : Rat)) heq
      grind
    have hdiv_eq : (1 - η) / u = (M : Rat) + (1 : Rat) / 2 := by
      rw [rat_div_eq_iff hune, hM_cast]
      dsimp only [η]
      rw [h2m]
      calc 1 - (2 * (m : Rat) - 1) * (u / 2)
          = pow2Rat k * u - (2 * (m : Rat) - 1) * (u / 2) := by rw [hcan_pu]
        _ = (pow2Rat k - (m : Rat) + (1 : Rat) / 2) * u := by grind
    have hfl : ((1 - η) / u).floor = M := by
      rw [hdiv_eq]
      apply rat_floor_eq_of_bounds <;> grind
    have hq_cases : qRoundEven ((1 - η) / u) = M ∨ qRoundEven ((1 - η) / u) = M + 1 := by
      unfold qRoundEven
      dsimp only
      rw [hfl, hdiv_eq]
      have hfrac : ((M : Rat) + (1 : Rat) / 2) - (M : Rat) = (1 : Rat) / 2 := by grind
      rw [hfrac]
      have h1 : ¬ ((1 : Rat) / 2 < (1 : Rat) / 2) := by grind
      simp only [h1, ↓reduceIte]
      by_cases he : M % 2 = 0 <;> simp [he]
    have herr : rabs (quantGrid u (1 - η) - (1 - η)) = u / 2 := by
      unfold quantGrid
      have h1η : 1 - η = ((M : Rat) + (1 : Rat) / 2) * u := by
        rw [← hdiv_eq]; exact (rat_div_mul_cancel hune).symm
      cases hq_cases with
      | inl hEq =>
          rw [hEq, h1η]
          have hdiff : (M : Rat) * u - ((M : Rat) + (1 : Rat) / 2) * u = -(u / 2) := by grind
          rw [hdiff, rabs_neg]
          unfold rabs; split <;> grind
      | inr hEq =>
          rw [hEq, h1η]
          have hcast : ((M + 1 : Int) : Rat) = (M : Rat) + 1 := by grind
          rw [hcast]
          have hdiff : ((M : Rat) + 1) * u - ((M : Rat) + (1 : Rat) / 2) * u = u / 2 := by grind
          rw [hdiff]
          unfold rabs; split <;> grind
    exact ⟨herr, by rw [herr]⟩
  · intro u η c ε hu hu2 hηhalf hc hε
    have hη0 : 0 < η := by grind
    have hprod_ne : (-η) * c ≠ 0 := by
      have hm := Rat.mul_pos hη0 hc; grind
    have hnum_eq : ((-η) * c * (1 + ε)) - ((-η) * c) = ((-η) * c) * ε := by grind
    have hrel_dir : rabs (((-η) * c * (1 + ε)) - ((-η) * c)) / rabs ((-η) * c) = rabs ε := by
      rw [hnum_eq, rabs_mul]
      have hpos : 0 < rabs ((-η) * c) := by unfold rabs; split <;> grind
      rw [rat_div_eq_iff (by grind)]; grind
    have hrt_gt : u < (u / 2) / η := by
      rw [rat_lt_div_iff hη0]
      have hm := Rat.mul_pos hu (b := (1 : Rat) / 2 - η) (by grind)
      grind
    have hratio : ((u / 2) / η) / u = (1 : Rat) / (2 * η) := by
      have hden : 2 * η ≠ 0 := by grind
      rw [eq_comm, rat_div_eq_iff hden]
      have hcan1 : ((u / 2) / η) * η = u / 2 := rat_div_mul_cancel (by grind)
      have hcan2 : (u / 2) * 2 = u := by grind
      rw [Rat.div_def]
      calc (1 : Rat) = u * u⁻¹ := (Rat.mul_inv_cancel u (by grind)).symm
        _ = (((u / 2) / η * η) * 2) * u⁻¹ := by rw [hcan1, hcan2]
        _ = (u / 2) / η * u⁻¹ * (2 * η) := by grind
    refine ⟨by rw [hrel_dir]; exact hε, hrt_gt, hratio⟩

/-! ## Group 5 (`W3-1B`): `Roofline_C_bw` Scalar Self-Cancellation & `s_bw` Separation -/

theorem thm_g5_roofline_scalar_self_cancellation :
    (∀ (B1 B2 T1 T2 c : Rat) (p : Nat),
      0 < T1 → 0 < T2 → 0 < c →
      (kleinrockPow B1 (c * T1) p ≤ kleinrockPow B2 (c * T2) p ↔
        kleinrockPow B1 T1 p ≤ kleinrockPow B2 T2 p) ∧
      (kleinrockPow B1 (c * T1) p < kleinrockPow B2 (c * T2) p ↔
        kleinrockPow B1 T1 p < kleinrockPow B2 T2 p)) ∧
    (∀ {M : Nat} (B T : Fin M → Rat) (c : Rat) (bStar : Fin M),
      0 < c → (∀ i, 0 < T i) →
      ((∀ i, kleinrockPow (B i) (c * T i) 2 ≤ kleinrockPow (B bStar) (c * T bStar) 2) ↔
        (∀ i, kleinrockPow (B i) (T i) 2 ≤ kleinrockPow (B bStar) (T bStar) 2))) := by
  have hmain : ∀ (B1 B2 T1 T2 c : Rat) (p : Nat),
      0 < T1 → 0 < T2 → 0 < c →
      (kleinrockPow B1 (c * T1) p ≤ kleinrockPow B2 (c * T2) p ↔
        kleinrockPow B1 T1 p ≤ kleinrockPow B2 T2 p) ∧
      (kleinrockPow B1 (c * T1) p < kleinrockPow B2 (c * T2) p ↔
        kleinrockPow B1 T1 p < kleinrockPow B2 T2 p) := by
    intro B1 B2 T1 T2 c p hT1 hT2 hc
    have hcp : 0 < rpow c p := rpow_pos hc p
    have h1p : 0 < rpow T1 p := rpow_pos hT1 p
    have h2p : 0 < rpow T2 p := rpow_pos hT2 p
    have hscale : ∀ (B T : Rat), 0 < T →
        kleinrockPow B (c * T) p = kleinrockPow B T p / rpow c p := by
      intro B T hT
      unfold kleinrockPow
      rw [rpow_mul_distrib]
      have hTp : 0 < rpow T p := rpow_pos hT p
      have hprod_ne : rpow c p * rpow T p ≠ 0 := by have := Rat.mul_pos hcp hTp; grind
      rw [eq_comm, rat_div_eq_iff (by grind : rpow c p ≠ 0)]
      rw [rat_div_eq_iff (by grind : rpow T p ≠ 0)]
      have hcan2 := rat_div_mul_cancel (a := rpow c p * rpow T p) (b := B) hprod_ne
      calc B = B / (rpow c p * rpow T p) * (rpow c p * rpow T p) := hcan2.symm
        _ = B / (rpow c p * rpow T p) * rpow c p * rpow T p := by grind
    rw [hscale B1 T1 hT1, hscale B2 T2 hT2]
    constructor
    · rw [rat_div_le_iff hcp, rat_div_mul_cancel (by grind)]
    · rw [rat_div_lt_iff hcp, rat_div_mul_cancel (by grind)]
  refine ⟨hmain, ?_⟩
  intro M B T c bStar hc hT
  constructor
  · intro h i; exact (hmain (B i) (B bStar) (T i) (T bStar) c 2 (hT i) (hT bStar) hc).1.mp (h i)
  · intro h i; exact (hmain (B i) (B bStar) (T i) (T bStar) c 2 (hT i) (hT bStar) hc).1.mpr (h i)

theorem thm_g5_roofline_c_bw_knee_separation_and_identifiability :
    (∀ B s_bw s_comp a b : Rat,
      0 < B → 0 < s_bw → 0 < s_comp → 0 < a → 0 < b →
      denseRooflinePower B s_bw s_comp a b ≤ (1 : Rat) / (2 * s_bw * s_comp * a * b) ∧
      (denseRooflinePower B s_bw s_comp a b = (1 : Rat) / (2 * s_bw * s_comp * a * b) ↔
        B = (s_bw * a) / (s_comp * b))) ∧
    (denseRooflinePower 8 4 1 16 1 < denseRooflinePower 64 4 1 16 1 ∧
     denseRooflinePower 64 1 2 16 1 < denseRooflinePower 8 1 2 16 1) ∧
    (∀ (tb1 tc1 tb2 tc2 s_bw2 s_comp2 : Rat),
      let det : Rat := tb1 * tc2 - tb2 * tc1
      let y1 : Rat := s_bw2 * tb1 + s_comp2 * tc1
      let y2 : Rat := s_bw2 * tb2 + s_comp2 * tc2
      det ≠ 0 →
      (y1 * tc2 - y2 * tc1) / det = s_bw2 ∧
      (tb1 * y2 - tb2 * y1) / det = s_comp2) := by
  refine ⟨?_, by decide +kernel, ?_⟩
  · intro B s_bw s_comp a b hB hbw hcomp ha hb
    let X : Rat := s_bw * a
    let Y : Rat := s_comp * b * B
    have hX : 0 < X := Rat.mul_pos hbw ha
    have hY : 0 < Y := Rat.mul_pos (Rat.mul_pos hcomp hb) hB
    have hden_pos : 0 < X * X + Y * Y := by
      have hx2 := Rat.mul_pos hX hX; have hy2 := Rat.mul_pos hY hY; grind
    have h2pos : 0 < 2 * s_bw * s_comp * a * b := by
      have h1 := Rat.mul_pos hbw hcomp
      have h2 := Rat.mul_pos ha hb
      have h3 := Rat.mul_pos h1 h2
      grind
    have hdiff_sq : X * X + Y * Y - 2 * X * Y = (X - Y) * (X - Y) := by grind
    have hamgm : 2 * X * Y ≤ X * X + Y * Y := by
      have hsq := sq_nonneg (X - Y); grind
    have hpow_eq : denseRooflinePower B s_bw s_comp a b = B / (X * X + Y * Y) := by
      unfold denseRooflinePower rooflineCBwPower X Y
      have hYeq : (s_comp * (b * B)) * (s_comp * (b * B)) = (s_comp * b * B) * (s_comp * b * B) := by grind
      rw [hYeq]
    rw [hpow_eq]
    constructor
    · rw [rat_div_le_iff hden_pos]
      have heq : B * (2 * s_bw * s_comp * a * b) = 2 * X * Y := by dsimp only [X, Y]; grind
      have h1 : B * (2 * s_bw * s_comp * a * b) ≤ X * X + Y * Y := by rw [heq]; exact hamgm
      have h2 : B ≤ (X * X + Y * Y) / (2 * s_bw * s_comp * a * b) := (rat_le_div_iff h2pos).mpr h1
      have h3 : (1 : Rat) / (2 * s_bw * s_comp * a * b) * (X * X + Y * Y) =
          (X * X + Y * Y) / (2 * s_bw * s_comp * a * b) := by
        rw [Rat.div_def, Rat.div_def]; grind
      rw [h3]; exact h2
    · constructor
      · intro heq
        have hmul : B * (2 * s_bw * s_comp * a * b) = X * X + Y * Y := by
          have h1 := (rat_div_eq_iff (by grind : X * X + Y * Y ≠ 0)).mp heq
          have h2 : (1 : Rat) / (2 * s_bw * s_comp * a * b) * (X * X + Y * Y) =
              (X * X + Y * Y) / (2 * s_bw * s_comp * a * b) := by
            rw [Rat.div_def, Rat.div_def]; grind
          rw [h2] at h1
          exact ((rat_div_eq_iff (by grind : 2 * s_bw * s_comp * a * b ≠ 0)).mp h1.symm).symm
        have hxy0 : (X - Y) * (X - Y) = 0 := by
          have : B * (2 * s_bw * s_comp * a * b) = 2 * X * Y := by dsimp only [X, Y]; grind
          grind
        have hXY : X = Y := by
          apply Classical.byContradiction
          intro hne
          have := sq_pos_of_ne_zero (x := X - Y) (by grind)
          grind
        have hsb_ne : s_comp * b ≠ 0 := by have := Rat.mul_pos hcomp hb; grind
        rw [eq_comm, rat_div_eq_iff hsb_ne]
        dsimp only [X, Y] at hXY
        grind
      · intro hB_eq
        have hsb_ne : s_comp * b ≠ 0 := by have := Rat.mul_pos hcomp hb; grind
        have hXY : X = Y := by
          dsimp only [X, Y]
          rw [hB_eq, rat_mul_div_cancel hsb_ne]
        rw [← hXY]
        rw [rat_div_eq_iff (by grind : X * X + X * X ≠ 0)]
        have h1 : (1 : Rat) / (2 * s_bw * s_comp * a * b) * (X * X + X * X) =
            (X * X + X * X) / (2 * s_bw * s_comp * a * b) := by
          rw [Rat.div_def, Rat.div_def]; grind
        rw [h1, eq_comm, rat_div_eq_iff (by grind : 2 * s_bw * s_comp * a * b ≠ 0)]
        have hB_mul : B * (s_comp * b) = X := by
          rw [hB_eq]; exact rat_div_mul_cancel hsb_ne
        calc X * X + X * X = 2 * X * X := by grind
          _ = 2 * X * (B * (s_comp * b)) := by rw [hB_mul]
          _ = B * (2 * s_bw * s_comp * a * b) := by dsimp only [X]; grind
  · intro tb1 tc1 tb2 tc2 s_bw2 s_comp2 det y1 y2 hdet
    constructor
    · rw [rat_div_eq_iff hdet]; dsimp only [det, y1, y2]; grind
    · rw [rat_div_eq_iff hdet]; dsimp only [det, y1, y2]; grind

/-! ## Group 6 (`W3-12B + W3-6A`): `D16CW`/`RM(2,4)` LUT, Free True `E8` Parity & `H4` 600-Cell -/

theorem thm_g6_d16cw_rm24_lut_explosion_refutation :
    flatMaskLutBytes 8 12 7 = 32 ∧
    flatMaskLutBytes 8 13 7 = 64 ∧
    (∀ k_sign : Nat, k_sign ≤ 15 → 1024 ≤ flatMaskLutBytes 16 24 k_sign) ∧
    (∀ k_sign : Nat, k_sign ≤ 15 → 4096 ≤ flatMaskLutBytes 16 26 k_sign) ∧
    flatMaskLutBytes 16 24 11 = 16384 ∧
    (∀ k_mask : Nat, k_mask ≤ 6 → ((11 + k_mask : Nat) : Rat) / 16 < (3 : Rat) / 2) ∧
    (1 + 28 = 29 ∧ 29 + 35 = 64 ∧ 24 + 8 = 32) := by
  refine ⟨by decide, by decide, ?_, ?_, by decide, ?_, by decide⟩
  · intro k hk
    unfold flatMaskLutBytes
    have hpow : 2 ^ 9 ≤ 2 ^ (24 - k) := Nat.pow_le_pow_right (by decide) (by omega)
    have : 2 * 2 ^ 9 = 1024 := by decide
    omega
  · intro k hk
    unfold flatMaskLutBytes
    have hpow : 2 ^ 11 ≤ 2 ^ (26 - k) := Nat.pow_le_pow_right (by decide) (by omega)
    have : 2 * 2 ^ 11 = 4096 := by decide
    omega
  · intro k hk
    rw [rat_div_lt_iff (by grind)]
    have hle : ((11 + k : Nat) : Rat) ≤ (17 : Nat) := natCast_le_rat (by omega)
    grind

private theorem sumIntFin_e8cw_mod4 : {n : Nat} → (s m : Fin n → Bool) →
    sumIntFin (fun i => e8cwCoord (s i) (m i)) % 4 =
      ((n : Int) + 2 * (if xorFin s = xorFin m then 0 else 1)) % 4
  | 0, _, _ => by simp [sumIntFin, xorFin]
  | n + 1, s, m => by
      simp only [sumIntFin, xorFin]
      have ih := sumIntFin_e8cw_mod4 (n := n) (fun i => s i.succ) (fun i => m i.succ)
      have h0 : e8cwCoord (s 0) (m 0) % 4 = (1 + 2 * (if s 0 = m 0 then 0 else 1)) % 4 := by
        cases s 0 <;> cases m 0 <;> decide
      have hadd := Int.add_emod (e8cwCoord (s 0) (m 0))
        (sumIntFin (fun i => e8cwCoord (s i.succ) (m i.succ))) 4
      rw [hadd, h0, ih]
      clear hadd h0 ih
      rcases Bool.eq_false_or_eq_true (s 0) with h1 | h1 <;>
      rcases Bool.eq_false_or_eq_true (m 0) with h2 | h2 <;>
      rcases Bool.eq_false_or_eq_true (xorFin (fun i => s i.succ)) with h3 | h3 <;>
      rcases Bool.eq_false_or_eq_true (xorFin (fun i => m i.succ)) with h4 | h4 <;>
      simp [h1, h2, h3, h4] <;> omega

private theorem e8cwCoord_odd (s m : Bool) : e8cwCoord s m % 2 = 1 := by
  cases s <;> cases m <;> decide

private theorem e8cwCoord_inj {s1 m1 s2 m2 : Bool} (h : e8cwCoord s1 m1 = e8cwCoord s2 m2) :
    s1 = s2 ∧ m1 = m2 := by
  cases s1 <;> cases m1 <;> cases s2 <;> cases m2 <;> simp [e8cwCoord] at h ⊢

private theorem sumIntFin_sub : {n : Nat} → (a b : Fin n → Int) →
    sumIntFin (fun i => a i - b i) = sumIntFin a - sumIntFin b
  | 0, _, _ => by simp [sumIntFin]
  | n + 1, a, b => by simp only [sumIntFin, sumIntFin_sub (n := n)]; omega

private theorem sumIntFin_mul_left : {n : Nat} → (c : Int) → (a : Fin n → Int) →
    sumIntFin (fun i => c * a i) = c * sumIntFin a
  | 0, _, _ => by simp [sumIntFin]
  | n + 1, c, a => by
      simp only [sumIntFin, sumIntFin_mul_left (n := n)]
      grind

private theorem sumIntFin_sq_mod2 : {n : Nat} → (t : Fin n → Int) →
    sumIntFin (fun i => t i * t i) % 2 = sumIntFin t % 2
  | 0, _ => by simp [sumIntFin]
  | n + 1, t => by
      simp only [sumIntFin]
      have ih := sumIntFin_sq_mod2 (n := n) (fun i => t i.succ)
      have hsq : (t 0 * t 0) % 2 = t 0 % 2 := by
        have h := Int.mul_emod (t 0) (t 0) 2
        rw [h]
        have hm : t 0 % 2 = 0 ∨ t 0 % 2 = 1 := by omega
        rcases hm with hm0 | hm1
        · rw [hm0]; decide
        · rw [hm1]; decide
      omega

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have h' : 0 ≤ -x := by omega
    have hm := Int.mul_nonneg h' h'
    grind

private theorem int_sq_pos_of_ne_zero {x : Int} (hx : x ≠ 0) : 1 ≤ x * x := by
  by_cases h : 1 ≤ x
  · have := Int.mul_le_mul h h (by omega) (by omega); grind
  · have h' : 1 ≤ -x := by omega
    have := Int.mul_le_mul h' h' (by omega) (by omega); grind

private theorem sumIntFin_sq_nonneg : {n : Nat} → (t : Fin n → Int) →
    0 ≤ sumIntFin (fun i => t i * t i)
  | 0, _ => by simp [sumIntFin]
  | n + 1, t => by
      simp only [sumIntFin]
      have h0 := int_sq_nonneg (t 0)
      have hr := sumIntFin_sq_nonneg (n := n) (fun i => t i.succ)
      omega

private theorem sumIntFin_sq_pos_of_exists : {n : Nat} → (t : Fin n → Int) →
    (∃ i, t i ≠ 0) → 1 ≤ sumIntFin (fun i => t i * t i)
  | 0, _, ⟨i, _⟩ => Fin.elim0 i
  | n + 1, t, ⟨i, hi⟩ => by
      simp only [sumIntFin]
      cases i using Fin.cases with
      | zero =>
          have h0 := int_sq_pos_of_ne_zero hi
          have hr := sumIntFin_sq_nonneg (n := n) (fun j => t j.succ)
          omega
      | succ k =>
          have h0 := int_sq_nonneg (t 0)
          have hr := sumIntFin_sq_pos_of_exists (n := n) (fun j => t j.succ) ⟨k, hi⟩
          omega

private theorem sumIntFin_congr : {n : Nat} → {a b : Fin n → Int} →
    (∀ i, a i = b i) → sumIntFin a = sumIntFin b
  | 0, _, _, _ => rfl
  | n + 1, _, _, hab => by
      simp only [sumIntFin, hab 0, sumIntFin_congr (n := n) (fun i => hab i.succ)]

theorem thm_g6_free_true_e8_coset_parity_doubles_dmin_sq :
    (∀ (s m : Fin 8 → Bool),
      sumIntFin (e8cwVec s m) % 4 = 0 ↔ xorFin s = xorFin m) ∧
    (∀ (s1 m1 s2 m2 : Fin 8 → Bool),
      xorFin s1 = xorFin m1 → xorFin s2 = xorFin m2 →
      (∃ i : Fin 8, s1 i ≠ s2 i ∨ m1 i ≠ m2 i) →
      8 ≤ distSqInt (e8cwVec s1 m1) (e8cwVec s2 m2)) ∧
    (let z8 : Fin 8 → Bool := fun _ => false
     let s2 : Fin 8 → Bool := fun i => decide (i.val < 2)
     let m1 : Fin 8 → Bool := fun i => decide (i.val = 0)
     xorFin z8 = xorFin z8 ∧ xorFin s2 = xorFin z8 ∧
     distSqInt (e8cwVec z8 z8) (e8cwVec s2 z8) = 8 ∧
     distSqInt (e8cwVec z8 z8) (e8cwVec z8 m1) = 4) := by
  have hmod4 : ∀ (s m : Fin 8 → Bool),
      sumIntFin (e8cwVec s m) % 4 = 0 ↔ xorFin s = xorFin m := by
    intro s m
    have h := sumIntFin_e8cw_mod4 s m
    unfold e8cwVec
    rw [h]
    by_cases heq : xorFin s = xorFin m <;> simp [heq]
  refine ⟨hmod4, ?_, by decide⟩
  intro s1 m1 s2 m2 hp1 hp2 ⟨i0, hne⟩
  have hs1 : sumIntFin (e8cwVec s1 m1) % 4 = 0 := (hmod4 s1 m1).mpr hp1
  have hs2 : sumIntFin (e8cwVec s2 m2) % 4 = 0 := (hmod4 s2 m2).mpr hp2
  let t : Fin 8 → Int := fun i => (e8cwVec s1 m1 i - e8cwVec s2 m2 i) / 2
  have h2t : ∀ i : Fin 8, e8cwVec s1 m1 i - e8cwVec s2 m2 i = 2 * t i := by
    intro i
    dsimp only [t, e8cwVec]
    have ho1 := e8cwCoord_odd (s1 i) (m1 i)
    have ho2 := e8cwCoord_odd (s2 i) (m2 i)
    omega
  have hsum2t : sumIntFin (fun i => 2 * t i) = sumIntFin (e8cwVec s1 m1) - sumIntFin (e8cwVec s2 m2) := by
    rw [← sumIntFin_sub]
    exact sumIntFin_congr (fun i => (h2t i).symm)
  rw [sumIntFin_mul_left] at hsum2t
  have hsum_even : sumIntFin t % 2 = 0 := by omega
  have hsq_even : sumIntFin (fun i => t i * t i) % 2 = 0 := by
    rw [sumIntFin_sq_mod2]; exact hsum_even
  have ht0_ne : t i0 ≠ 0 := by
    intro h0
    have heq := h2t i0
    rw [h0] at heq
    have hce : e8cwCoord (s1 i0) (m1 i0) = e8cwCoord (s2 i0) (m2 i0) := by
      unfold e8cwVec at heq; omega
    have ⟨hs, hm⟩ := e8cwCoord_inj hce
    cases hne with
    | inl h => exact h hs
    | inr h => exact h hm
  have hsq_pos : 1 ≤ sumIntFin (fun i => t i * t i) :=
    sumIntFin_sq_pos_of_exists t ⟨i0, ht0_ne⟩
  have hsq_ge2 : 2 ≤ sumIntFin (fun i => t i * t i) := by omega
  have hdist : distSqInt (e8cwVec s1 m1) (e8cwVec s2 m2) = 4 * sumIntFin (fun i => t i * t i) := by
    unfold distSqInt
    rw [← sumIntFin_mul_left]
    apply sumIntFin_congr
    intro i
    rw [h2t i]
    grind
  omega

theorem thm_g6_h4_600cell_golden_norm_and_3shell_accounting :
    (h4Vertices600.length = 120 ∧
      h4Vertices600.Nodup ∧
      (∀ v ∈ h4Vertices600, goldenNormSq4 v.1 v.2.1 v.2.2.1 v.2.2.2 = ⟨4, 0⟩)) ∧
    (∀ s : Bool, goldenNormSq4 (gSign s gTwo) gZero gZero gZero = ⟨4, 0⟩) ∧
    (∀ s0 s1 s2 s3 : Bool,
      goldenNormSq4 (gSign s0 gOne) (gSign s1 gOne) (gSign s2 gOne) (gSign s3 gOne) = ⟨4, 0⟩) ∧
    (∀ s0 s1 s2 : Bool,
      goldenNormSq4 (gSign s0 gPhi) (gSign s1 gOne) (gSign s2 gPhiInv) gZero = ⟨4, 0⟩) ∧
    (∀ x0 x1 x2 x3 : GoldenInt,
      goldenNormSq4 x1 x0 x2 x3 = goldenNormSq4 x0 x1 x2 x3 ∧
      goldenNormSq4 x0 x2 x1 x3 = goldenNormSq4 x0 x1 x2 x3 ∧
      goldenNormSq4 x0 x1 x3 x2 = goldenNormSq4 x0 x1 x2 x3) ∧
    (8 + 16 + 96 = 120 ∧ (120 : Int) - 720 + 1200 - 600 = 0 ∧
      2 * 720 = 12 * 120 ∧ 4 * 600 = 20 * 120) ∧
    (16 + 120 + 120 = 256 ∧ 8 + 60 + 60 = 128 ∧ 128 * 4 * 2 = 1024 ∧ 240 + 16 = 256) ∧
    (∀ a b c : Nat,
      (a = 8 ∨ a = 16 ∨ a = 24 ∨ a = 120) →
      (b = 8 ∨ b = 16 ∨ b = 24 ∨ b = 120) →
      (c = 8 ∨ c = 16 ∨ c = 24 ∨ c = 120) →
      a ≤ b → b ≤ c → a + b + c = 256 →
      a = 16 ∧ b = 120 ∧ c = 120) ∧
    (30 * 4 + 8 = 128 ∧ 30 + 1 + 1 = 32 ∧ 30 * 128 * 4 = 15360 ∧
      15360 ≤ 16384 ∧ 16384 < 30 * 128 * 8) := by
  refine ⟨⟨by decide +kernel, by decide +kernel, by decide +kernel⟩,
    ?_, ?_, ?_, ?_, by decide, by decide, ?_, by decide⟩
  · intro s; cases s <;> decide
  · intro s0 s1 s2 s3; cases s0 <;> cases s1 <;> cases s2 <;> cases s3 <;> decide
  · intro s0 s1 s2; cases s0 <;> cases s1 <;> cases s2 <;> decide
  · intro x0 x1 x2 x3
    unfold goldenNormSq4 GoldenInt.add GoldenInt.mul
    refine ⟨?_, ?_, ?_⟩ <;> (congr 1 <;> grind)
  · intro a b c ha hb hc hab hbc hsum
    rcases ha with rfl | rfl | rfl | rfl <;>
    rcases hb with rfl | rfl | rfl | rfl <;>
    rcases hc with rfl | rfl | rfl | rfl <;> omega



/-! ## Group 7 (`P4A-1b`): `GDN-Fovea` Fast-Head Floor, Forget-Faster `κ > 1` & Memory Crossover -/

private theorem rat_div_lt_div_of_lt {a b c : Rat} (ha : 0 < a) (hb : 0 < b) (hbc : b < c) :
    a / c < a / b := by
  have hc : 0 < c := by grind
  rw [rat_div_lt_iff hc]
  have h1 : a * b < a * c := by
    have hm := Rat.mul_pos ha (b := c - b) (by grind)
    grind
  have h2 : a * b < ((a / b) * c) * b := by
    have hcan := rat_div_mul_cancel (a := b) (b := a) (by grind)
    calc a * b < a * c := h1
      _ = ((a / b) * b) * c := by rw [hcan]
      _ = ((a / b) * c) * b := by grind
  apply Classical.byContradiction
  intro hge
  have hm := Rat.mul_nonneg (a := a - (a / b) * c) (b := b) (by grind) (by grind)
  grind

private theorem rat_div_lt_div_iff {a b c d : Rat} (hb : 0 < b) (hd : 0 < d) :
    a / b < c / d ↔ a * d < c * b := by
  have hcanb : (a / b) * b = a := rat_div_mul_cancel (by grind)
  have hcand : (c / d) * d = c := rat_div_mul_cancel (by grind)
  constructor
  · intro hlt
    have hm := Rat.mul_pos (a := c / d - a / b) (b := b * d) (by grind) (Rat.mul_pos hb hd)
    calc a * d = ((a / b) * b) * d := by rw [hcanb]
      _ < ((c / d) * d) * b := by grind
      _ = c * b := by rw [hcand]
  · intro hlt
    apply Classical.byContradiction
    intro hge
    have hbd_pos : 0 < b * d := Rat.mul_pos hb hd
    have hm := Rat.mul_nonneg (a := a / b - c / d) (b := b * d) (by grind) (by grind)
    have h1 : (a / b) * (b * d) = a * d := by
      calc (a / b) * (b * d) = ((a / b) * b) * d := by grind
        _ = a * d := by rw [hcanb]
    have h2 : (c / d) * (b * d) = c * b := by
      calc (c / d) * (b * d) = ((c / d) * d) * b := by grind
        _ = c * b := by rw [hcand]
    grind

theorem thm_g7_gdn_fovea_fast_head_floor_and_256x_penalty :
    (∀ (c g : Rat) (b : Nat),
      0 < c → 0 ≤ g → g < 1 →
      gdnSteadyVar c 0 b = c / rpow 4 b ∧
      gdnSteadyVar c 0 b ≤ gdnSteadyVar c g b ∧
      (0 < g ↔ gdnSteadyVar c 0 b < gdnSteadyVar c g b)) ∧
    (∀ (c g : Rat) (b1 b2 : Nat),
      0 < c → 0 ≤ g → g < 1 → b1 ≤ b2 →
      gdnSteadyVar c g b1 = rpow 4 (b2 - b1) * gdnSteadyVar c g b2) ∧
    (∀ (c g : Rat),
      0 < c → 0 ≤ g → g < 1 →
      gdnSteadyVar c g 4 = 256 * gdnSteadyVar c g 8) := by
  have hden_pos : ∀ g : Rat, 0 ≤ g → g < 1 → 0 < 1 - g * g := by
    intro g hg0 hg1
    have h1 := Rat.mul_pos (a := 1 - g) (b := 1 + g) (by grind) (by grind)
    grind
  have hscale : ∀ (c g : Rat) (b1 b2 : Nat),
      0 < c → 0 ≤ g → g < 1 → b1 ≤ b2 →
      gdnSteadyVar c g b1 = rpow 4 (b2 - b1) * gdnSteadyVar c g b2 := by
    intro c g b1 b2 _ hg0 hg1 hle
    have h1g : 0 < 1 - g * g := hden_pos g hg0 hg1
    have hb1 : 0 < rpow 4 b1 := rpow_pos (by grind) b1
    have hb2 : 0 < rpow 4 b2 := rpow_pos (by grind) b2
    have hpow : rpow (4 : Rat) b2 = rpow 4 (b2 - b1) * rpow 4 b1 := by
      have heq : b2 = (b2 - b1) + b1 := by omega
      conv => lhs; rw [heq]
      exact rpow_add 4 (b2 - b1) b1
    unfold gdnSteadyVar
    have hnum : c / rpow 4 b1 = rpow 4 (b2 - b1) * (c / rpow 4 b2) := by
      rw [hpow]
      have hne1 : rpow (4 : Rat) b1 ≠ 0 := by grind
      have hne2 : rpow (4 : Rat) (b2 - b1) * rpow 4 b1 ≠ 0 := by
        have := Rat.mul_pos (rpow_pos (x := (4 : Rat)) (by grind) (b2 - b1)) hb1; grind
      rw [rat_div_eq_iff hne1]
      have hcan := rat_div_mul_cancel (a := rpow (4 : Rat) (b2 - b1) * rpow 4 b1) (b := c) hne2
      calc c = c / (rpow 4 (b2 - b1) * rpow 4 b1) * (rpow 4 (b2 - b1) * rpow 4 b1) := hcan.symm
        _ = rpow 4 (b2 - b1) * (c / (rpow 4 (b2 - b1) * rpow 4 b1)) * rpow 4 b1 := by grind
    rw [hnum, Rat.div_def, Rat.div_def]
    grind
  refine ⟨?_, hscale, ?_⟩
  · intro c g b hc hg0 hg1
    have h1g : 0 < 1 - g * g := hden_pos g hg0 hg1
    have hb : 0 < rpow 4 b := rpow_pos (by grind) b
    have hA : 0 < c / rpow 4 b := rat_div_pos hc hb
    have h0 : gdnSteadyVar c 0 b = c / rpow 4 b := by
      unfold gdnSteadyVar
      have h1 : (1 : Rat) - 0 * 0 = 1 := by grind
      rw [h1, Rat.div_def]
      grind
    refine ⟨h0, ?_, ?_⟩
    · rw [h0]
      unfold gdnSteadyVar
      rw [rat_le_div_iff h1g]
      have hgg : 0 ≤ (c / rpow 4 b) * (g * g) := Rat.mul_nonneg (by grind) (sq_nonneg g)
      grind
    · rw [h0]
      unfold gdnSteadyVar
      rw [rat_lt_div_iff h1g]
      constructor
      · intro hgp
        have hgg : 0 < (c / rpow 4 b) * (g * g) := Rat.mul_pos hA (Rat.mul_pos hgp hgp)
        grind
      · intro hlt
        apply Classical.byContradiction
        intro hnot
        have hg_eq : g = 0 := by grind
        rw [hg_eq] at hlt
        grind
  · intro c g hc hg0 hg1
    have h := hscale c g 4 8 hc hg0 hg1 (by decide)
    have h4 : rpow (4 : Rat) (8 - 4) = 256 := by
      show rpow (4 : Rat) 4 = 256
      simp [rpow]; grind
    rw [h4] at h
    exact h

theorem thm_g7_forget_faster_kappa_collapse :
    (∀ (g : Rat) (κ T : Nat),
      0 < g → g < 1 → 2 ≤ κ → 1 ≤ T →
      rpow (rpow g κ) T = rpow g T * rpow g ((κ - 1) * T) ∧
      rpow (rpow g κ) T < rpow g T) ∧
    (∀ (g : Rat) (κ1 κ2 T : Nat),
      0 < g → g < 1 → κ1 < κ2 → 1 ≤ T →
      rpow (rpow g κ2) T < rpow (rpow g κ1) T) ∧
    (∀ (h : Rat) (p q T : Nat),
      0 < h → h < 1 → 1 ≤ q → q < p → 1 ≤ T →
      rpow (rpow h p) T = rpow (rpow h q) T * rpow h ((p - q) * T) ∧
      rpow (rpow h p) T < rpow (rpow h q) T) ∧
    (rpow ((9 : Rat) / 10) 10 < (2 : Rat) / 5 ∧
      rpow (rpow ((9 : Rat) / 10) 2) 10 < ((2 : Rat) / 5) * rpow ((9 : Rat) / 10) 10) := by
  have hgen : ∀ (x : Rat) (a b T : Nat),
      0 < x → x < 1 → a < b → 1 ≤ T →
      rpow (rpow x b) T = rpow (rpow x a) T * rpow x ((b - a) * T) ∧
      rpow (rpow x b) T < rpow (rpow x a) T := by
    intro x a b T hx0 hx1 hab hT
    have heq : b * T = a * T + (b - a) * T := by
      have hba : b = a + (b - a) := by omega
      conv => lhs; rw [hba]
      exact Nat.add_mul a (b - a) T
    have hmul : rpow (rpow x b) T = rpow (rpow x a) T * rpow x ((b - a) * T) := by
      rw [rpow_mul_exp, rpow_mul_exp, heq, rpow_add]
    refine ⟨hmul, ?_⟩
    rw [hmul]
    have hpos : 0 < rpow (rpow x a) T := rpow_pos (rpow_pos hx0 a) T
    have hdiff_pos : 0 < (b - a) * T := Nat.mul_pos (by omega) (by omega)
    have hlt1 : rpow x ((b - a) * T) < 1 := rpow_lt_one hx0 hx1 hdiff_pos
    have hm := Rat.mul_pos hpos (b := 1 - rpow x ((b - a) * T)) (by grind)
    grind
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro g κ T hg0 hg1 hκ hT
    have h := hgen g 1 κ T hg0 hg1 (by omega) hT
    have hr1 : rpow g 1 = g := by simp [rpow]
    rw [hr1] at h
    exact h
  · intro g κ1 κ2 T hg0 hg1 hlt hT
    exact (hgen g κ1 κ2 T hg0 hg1 hlt hT).2
  · intro h p q T hh0 hh1 _ hqp hT
    exact hgen h q p T hh0 hh1 hqp hT
  · have h10 : rpow ((9 : Rat) / 10) 10 < (2 : Rat) / 5 := by
      dsimp only [rpow]; grind
    refine ⟨h10, ?_⟩
    have h20 : rpow (rpow ((9 : Rat) / 10) 2) 10 =
        rpow ((9 : Rat) / 10) 10 * rpow ((9 : Rat) / 10) 10 := by
      rw [rpow_mul_exp]
      have h20' : 2 * 10 = 10 + 10 := by decide
      rw [h20', rpow_add]
    rw [h20]
    have hpos : 0 < rpow ((9 : Rat) / 10) 10 := rpow_pos (by grind) 10
    have hm := Rat.mul_pos (a := (2 : Rat) / 5 - rpow ((9 : Rat) / 10) 10) (b := rpow ((9 : Rat) / 10) 10)
      (by grind) hpos
    grind

theorem thm_g7_gdn_vs_kv_memory_crossover :
    (∀ B_gdn ΔB b_kv L : Rat,
      0 < B_gdn → 0 < ΔB → ΔB ≤ B_gdn → 0 < b_kv → 0 ≤ L →
      (L * b_kv ≤ B_gdn ↔ L ≤ B_gdn / b_kv) ∧
      ((1 : Rat) / 2 ≤ B_gdn / hybridSlotRam B_gdn b_kv L ↔ L ≤ B_gdn / b_kv) ∧
      (L * b_kv ≤ ΔB ↔ L ≤ ΔB / b_kv) ∧
      (L ≤ B_gdn / b_kv → ΔB / (2 * B_gdn) ≤ ΔB / hybridSlotRam B_gdn b_kv L)) ∧
    (∀ B_gdn ΔB b_kv L1 L2 : Rat,
      0 < B_gdn → 0 < ΔB → 0 < b_kv → 0 ≤ L1 → L1 < L2 →
      ΔB / hybridSlotRam B_gdn b_kv L2 < ΔB / hybridSlotRam B_gdn b_kv L1) ∧
    (let B_4b : Rat := (24 * 32 * 128 * 128 : Nat) * ((25 : Rat) / 16)
     let kv_4b : Rat := (8 * 2 * 4 * 256 : Nat) * ((9 : Rat) / 16)
     let B_35b : Rat := (30 * 32 * 128 * 128 : Nat) * ((25 : Rat) / 16)
     let kv_35b : Rat := (10 * 2 * 2 * 256 : Nat) * ((9 : Rat) / 16)
     B_4b / kv_4b = (6400 : Rat) / 3 ∧
     B_35b / kv_35b = (12800 : Rat) / 3) := by
  refine ⟨?_, ?_, ?_⟩
  · intro B_gdn ΔB b_kv L hB hΔ _ hkv hL
    have hLkv : 0 ≤ L * b_kv := Rat.mul_nonneg hL (by grind)
    have hram : 0 < hybridSlotRam B_gdn b_kv L := by unfold hybridSlotRam; grind
    refine ⟨(rat_le_div_iff hkv).symm, ?_, (rat_le_div_iff hkv).symm, ?_⟩
    · rw [rat_le_div_iff hram, rat_le_div_iff hkv]
      unfold hybridSlotRam
      constructor <;> intro h <;> grind
    · intro hle
      have hLle : L * b_kv ≤ B_gdn := (rat_le_div_iff hkv).mp hle
      have hram_le : hybridSlotRam B_gdn b_kv L ≤ 2 * B_gdn := by
        unfold hybridSlotRam; grind
      rw [rat_le_div_iff hram]
      have h1 : (ΔB / (2 * B_gdn)) * hybridSlotRam B_gdn b_kv L ≤ (ΔB / (2 * B_gdn)) * (2 * B_gdn) := by
        have hpos : 0 < ΔB / (2 * B_gdn) := rat_div_pos hΔ (by grind)
        have hm := Rat.mul_nonneg (a := ΔB / (2 * B_gdn)) (b := 2 * B_gdn - hybridSlotRam B_gdn b_kv L)
          (by grind) (by grind)
        grind
      rw [rat_div_mul_cancel (by grind : 2 * B_gdn ≠ 0)] at h1
      exact h1
  · intro B_gdn ΔB b_kv L1 L2 hB hΔ hkv hL1 h12
    have h1 : 0 < hybridSlotRam B_gdn b_kv L1 := by
      unfold hybridSlotRam; have := Rat.mul_nonneg hL1 (by grind : 0 ≤ b_kv); grind
    have h2 : 0 < hybridSlotRam B_gdn b_kv L2 := by
      unfold hybridSlotRam; have := Rat.mul_nonneg (by grind : 0 ≤ L2) (by grind : 0 ≤ b_kv); grind
    have hlt : hybridSlotRam B_gdn b_kv L1 < hybridSlotRam B_gdn b_kv L2 := by
      unfold hybridSlotRam
      have hm := Rat.mul_pos (a := L2 - L1) (b := b_kv) (by grind) hkv
      grind
    exact rat_div_lt_div_of_lt hΔ h1 hlt
  · dsimp only
    constructor <;> grind

/-! ## Group 8 (`P5B-1`): Localized-Burst Blindness of Global Quantiles vs `min_window_margin` -/

private def IsSortedRat : List Rat → Prop
  | [] => True
  | x :: xs => (∀ y ∈ xs, x ≤ y) ∧ IsSortedRat xs

private theorem mem_insertRat (x z : Rat) : ∀ xs : List Rat,
    z ∈ insertRat x xs ↔ z = x ∨ z ∈ xs
  | [] => by simp [insertRat]
  | y :: ys => by
      simp only [insertRat]
      by_cases hxy : x ≤ y
      · simp [hxy]
      · simp only [hxy, ↓reduceIte, List.mem_cons, mem_insertRat x z ys]
        constructor
        · intro h; rcases h with rfl | rfl | hmem <;> simp_all
        · intro h; rcases h with rfl | rfl | hmem <;> simp_all

private theorem insertRat_length (x : Rat) : ∀ xs : List Rat,
    (insertRat x xs).length = xs.length + 1
  | [] => rfl
  | y :: ys => by
      simp only [insertRat]
      by_cases hxy : x ≤ y
      · simp [hxy]
      · simp [hxy, insertRat_length x ys]

private theorem sortRat_length : ∀ xs : List Rat, (sortRat xs).length = xs.length
  | [] => rfl
  | x :: xs => by simp [sortRat, insertRat_length, sortRat_length xs]

private theorem finToList_length : {L : Nat} → (m : Fin L → Rat) → (finToList m).length = L
  | 0, _ => rfl
  | n + 1, m => by simp [finToList, finToList_length (L := n)]

private theorem insertRat_sorted (x : Rat) : ∀ {xs : List Rat},
    IsSortedRat xs → IsSortedRat (insertRat x xs)
  | [], _ => ⟨fun _ h => by simp at h, trivial⟩
  | y :: ys, ⟨hy, hys⟩ => by
      simp only [insertRat]
      by_cases hxy : x ≤ y
      · simp only [hxy, ↓reduceIte]
        refine ⟨?_, hy, hys⟩
        intro z hz
        simp only [List.mem_cons] at hz
        cases hz with
        | inl heq => rw [heq]; exact hxy
        | inr hmem => have := hy z hmem; grind
      · simp only [hxy, ↓reduceIte]
        refine ⟨?_, insertRat_sorted x hys⟩
        intro z hz
        rw [mem_insertRat] at hz
        cases hz with
        | inl heq => rw [heq]; grind
        | inr hmem => exact hy z hmem

private theorem sortRat_sorted : ∀ xs : List Rat, IsSortedRat (sortRat xs)
  | [] => trivial
  | x :: xs => insertRat_sorted x (sortRat_sorted xs)

private def countLtList (xs : List Rat) (θ : Rat) : Nat :=
  xs.foldr (fun x acc => (if x < θ then 1 else 0) + acc) 0

private theorem countLtList_insertRat (x θ : Rat) : ∀ xs : List Rat,
    countLtList (insertRat x xs) θ = (if x < θ then 1 else 0) + countLtList xs θ
  | [] => by simp [insertRat, countLtList]
  | y :: ys => by
      simp only [insertRat]
      by_cases hxy : x ≤ y
      · simp [hxy, countLtList]
      · simp only [hxy, ↓reduceIte]
        unfold countLtList
        simp only [List.foldr_cons]
        have ih := countLtList_insertRat x θ ys
        unfold countLtList at ih
        rw [ih]
        omega

private theorem countLtList_sortRat : ∀ (xs : List Rat) (θ : Rat),
    countLtList (sortRat xs) θ = countLtList xs θ
  | [], _ => rfl
  | x :: xs, θ => by
      simp only [sortRat, countLtList_insertRat, countLtList_sortRat xs θ]
      rfl

private theorem countLtList_finToList : {L : Nat} → (m : Fin L → Rat) → (θ : Rat) →
    countLtList (finToList m) θ = countLt m θ
  | 0, _, _ => rfl
  | n + 1, m, θ => by
      have ih := countLtList_finToList (L := n) (fun i => m i.succ) θ
      simp only [finToList, countLtList, List.foldr_cons, countLt, countTrue, sumNatFin] at ih ⊢
      rw [ih]
      by_cases h : m 0 < θ <;> simp [h]

private theorem countLtList_eq_zero_of_all_ge : ∀ {xs : List Rat} {θ : Rat},
    (∀ y ∈ xs, θ ≤ y) → countLtList xs θ = 0
  | [], _, _ => rfl
  | x :: xs, θ, hall => by
      have hx : θ ≤ x := hall x (by simp)
      have hnot : ¬ (x < θ) := by grind
      have ih := countLtList_eq_zero_of_all_ge (xs := xs) (θ := θ)
        (fun y hy => hall y (List.mem_cons_of_mem x hy))
      unfold countLtList at ih ⊢
      simp only [List.foldr_cons, hnot, ↓reduceIte, Nat.zero_add]
      exact ih

private theorem getD_mem_of_lt : ∀ {xs : List Rat} {k : Nat},
    k < xs.length → xs.getD k 0 ∈ xs
  | [], _, hk => by simp at hk
  | x :: _, 0, _ => by simp [List.getD]
  | _ :: xs, k + 1, hk => by
      simp only [List.getD, List.getElem?_cons_succ]
      have hmem := getD_mem_of_lt (xs := xs) (k := k) (by simp at hk; omega)
      simp only [List.getD] at hmem
      exact List.mem_cons_of_mem _ hmem

private theorem sorted_getD_ge_iff_countLtList_le : ∀ {ys : List Rat} {k : Nat} {θ : Rat},
    IsSortedRat ys → k < ys.length → (θ ≤ ys.getD k 0 ↔ countLtList ys θ ≤ k)
  | [], _, _, _, hk => by simp at hk
  | y :: rest, 0, θ, ⟨hy, _⟩, _ => by
      simp only [List.getD, List.getElem?_cons_zero, Option.getD_some]
      unfold countLtList
      simp only [List.foldr_cons]
      constructor
      · intro hθy
        have hnot : ¬ (y < θ) := by grind
        have hrest0 : countLtList rest θ = 0 :=
          countLtList_eq_zero_of_all_ge (fun z hz => by have := hy z hz; grind)
        unfold countLtList at hrest0
        simp [hnot, hrest0]
      · intro hle
        by_cases hlt : y < θ
        · simp [hlt] at hle
        · grind
  | y :: rest, k + 1, θ, ⟨hy, hrest⟩, hk => by
      have hk' : k < rest.length := by simp at hk; omega
      have ih := sorted_getD_ge_iff_countLtList_le hrest hk' (θ := θ)
      have hget : (y :: rest).getD (k + 1) 0 = rest.getD k 0 := by
        simp [List.getD]
      rw [hget]
      have hcnt : countLtList (y :: rest) θ = (if y < θ then 1 else 0) + countLtList rest θ := rfl
      rw [hcnt]
      by_cases hlt : y < θ
      · simp only [hlt, ↓reduceIte]
        rw [ih]
        omega
      · simp only [hlt, ↓reduceIte, Nat.zero_add]
        have hall : ∀ z ∈ rest, θ ≤ z := fun z hz => by have := hy z hz; grind
        have hrest0 : countLtList rest θ = 0 := countLtList_eq_zero_of_all_ge hall
        have hmem : rest.getD k 0 ∈ rest := getD_mem_of_lt hk'
        have hge : θ ≤ rest.getD k 0 := hall _ hmem
        constructor
        · intro _; omega
        · intro _; exact hge

private theorem countTrue_le_of_imp : {L : Nat} → {p q : Fin L → Bool} →
    (∀ i, p i = true → q i = true) → countTrue p ≤ countTrue q
  | 0, _, _, _ => Nat.le_refl 0
  | n + 1, p, q, himp => by
      have ih := countTrue_le_of_imp (L := n) (p := fun i => p i.succ) (q := fun i => q i.succ)
        (fun i hi => himp i.succ hi)
      unfold countTrue at ih ⊢
      dsimp only at ih
      simp only [sumNatFin]
      cases hp0 : p 0
      · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
        cases q 0 <;> simp <;> omega
      · have hq0 : q 0 = true := himp 0 hp0
        simp only [hq0, ↓reduceIte]
        omega

private theorem countTrue_all_true : {L : Nat} → {p : Fin L → Bool} →
    (∀ i, p i = true) → countTrue p = L
  | 0, _, _ => rfl
  | n + 1, p, hall => by
      have ih := countTrue_all_true (L := n) (p := fun i => p i.succ) (fun i => hall i.succ)
      unfold countTrue at ih ⊢
      dsimp only at ih
      simp only [sumNatFin, hall 0, ↓reduceIte]
      omega

private theorem countTrue_le_add_of_imp : {L : Nat} → {p q r : Fin L → Bool} →
    (∀ i, p i = true → q i = true ∨ r i = true) → countTrue p ≤ countTrue q + countTrue r
  | 0, _, _, _, _ => Nat.le_refl 0
  | n + 1, p, q, r, himp => by
      have ih := countTrue_le_add_of_imp (L := n) (p := fun i => p i.succ) (q := fun i => q i.succ)
        (r := fun i => r i.succ) (fun i hi => himp i.succ hi)
      unfold countTrue at ih ⊢
      dsimp only at ih
      simp only [sumNatFin]
      cases hp0 : p 0
      · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
        cases q 0 <;> cases r 0 <;> simp <;> omega
      · simp only [↓reduceIte]
        cases himp 0 hp0 with
        | inl hq0 => rw [hq0]; cases r 0 <;> simp <;> omega
        | inr hr0 => rw [hr0]; cases q 0 <;> simp <;> omega

theorem thm_g8_global_quantile_localized_burst_blindness :
    (∀ {L : Nat} (m : Fin L → Rat) (k : Nat) (θ : Rat),
      k < L → (θ ≤ orderStat m k ↔ countLt m θ ≤ k)) ∧
    (∀ {L : Nat} (m_clean m_corr : Fin L → Rat) (I : Fin L → Bool) (k : Nat),
      countTrue I ≤ k → k < L →
      (∀ i, I i = false → m_clean i ≤ m_corr i) →
      orderStat m_clean (k - countTrue I) ≤ orderStat m_corr k) ∧
    (∀ {L : Nat} (m : Fin L → Rat) (I : Fin L → Bool) (k : Nat) (c_clean : Rat),
      countTrue I ≤ k → k < L →
      (∀ i, I i = false → c_clean ≤ m i) →
      c_clean ≤ orderStat m k) ∧
    (∀ {L : Nat} (m : Fin L → Rat) (I : Fin L → Bool) (k : Nat) (c_clean : Rat),
      countTrue I ≤ k → k < L →
      (∀ i, I i = false → m i = c_clean) →
      (∀ i, I i = true → m i ≤ c_clean) →
      orderStat m k = c_clean) ∧
    (((16 : Rat) / 1500 < (1 : Rat) / 20) ∧ 16 ≤ 75) := by
  have hchar : ∀ {L : Nat} (m : Fin L → Rat) (k : Nat) (θ : Rat),
      k < L → (θ ≤ orderStat m k ↔ countLt m θ ≤ k) := by
    intro L m k θ hk
    unfold orderStat
    have hlen : k < (sortRat (finToList m)).length := by
      rw [sortRat_length, finToList_length]; exact hk
    rw [sorted_getD_ge_iff_countLtList_le (sortRat_sorted _) hlen,
      countLtList_sortRat, countLtList_finToList]
  have hclean_shift : ∀ {L : Nat} (m_clean m_corr : Fin L → Rat) (I : Fin L → Bool) (k : Nat),
      countTrue I ≤ k → k < L →
      (∀ i, I i = false → m_clean i ≤ m_corr i) →
      orderStat m_clean (k - countTrue I) ≤ orderStat m_corr k := by
    intro L m_clean m_corr I k hIk hkL hdom
    let θ : Rat := orderStat m_clean (k - countTrue I)
    rw [hchar m_corr k θ hkL]
    have hclean_cnt : countLt m_clean θ ≤ k - countTrue I :=
      (hchar m_clean (k - countTrue I) θ (by omega)).mp Rat.le_refl
    have hcorr_le : countLt m_corr θ ≤ countTrue I + countLt m_clean θ := by
      unfold countLt
      apply countTrue_le_add_of_imp
      intro i hi
      simp only [decide_eq_true_eq] at hi
      cases hIi : I i with
      | true => exact Or.inl rfl
      | false =>
          have hge_i := hdom i hIi
          exact Or.inr (by simp; grind)
    omega
  have hge : ∀ {L : Nat} (m : Fin L → Rat) (I : Fin L → Bool) (k : Nat) (c_clean : Rat),
      countTrue I ≤ k → k < L →
      (∀ i, I i = false → c_clean ≤ m i) →
      c_clean ≤ orderStat m k := by
    intro L m I k c_clean hIk hkL hclean
    rw [hchar m k c_clean hkL]
    have hle : countLt m c_clean ≤ countTrue I := by
      unfold countLt
      apply countTrue_le_of_imp
      intro i hi
      simp only [decide_eq_true_eq] at hi
      cases hIi : I i with
      | true => rfl
      | false =>
          have hge_i := hclean i hIi
          grind
    omega
  refine ⟨hchar, hclean_shift, hge, ?_, by constructor <;> grind⟩
  intro L m I k c_clean hIk hkL hclean hcorr
  have hlo : c_clean ≤ orderStat m k := hge m I k c_clean hIk hkL (fun i hi => by rw [hclean i hi]; exact Rat.le_refl)
  have hhi : orderStat m k ≤ c_clean := by
    apply Classical.byContradiction
    intro hgt
    have hlt_all : ∀ i : Fin L, m i < orderStat m k := by
      intro i
      cases hIi : I i with
      | false => have := hclean i hIi; grind
      | true => have := hcorr i hIi; grind
    have hcntL : countLt m (orderStat m k) = L := by
      unfold countLt
      apply countTrue_all_true
      intro i
      simp [hlt_all i]
    have hle_k : countLt m (orderStat m k) ≤ k := (hchar m k (orderStat m k) hkL).mp Rat.le_refl
    omega
  grind

private theorem minFinRat_le : {n : Nat} → (f : Fin (n + 1) → Rat) → (i : Fin (n + 1)) →
    minFinRat f ≤ f i
  | 0, f, i => by
      have hi : i = 0 := Fin.ext (by have := i.isLt; simp only [Fin.val_zero]; omega)
      subst hi
      simp [minFinRat]
  | n + 1, f, i => by
      simp only [minFinRat]
      cases i using Fin.cases with
      | zero => unfold rmin; split <;> grind
      | succ j =>
          have ih := minFinRat_le (n := n) (fun r => f r.succ) j
          unfold rmin; split <;> grind

private theorem le_minFinRat : {n : Nat} → (f : Fin (n + 1) → Rat) → (c : Rat) →
    (∀ i, c ≤ f i) → c ≤ minFinRat f
  | 0, f, c, hall => by simp [minFinRat]; exact hall 0
  | n + 1, f, c, hall => by
      simp only [minFinRat]
      have h0 := hall 0
      have ih := le_minFinRat (n := n) (fun r => f r.succ) c (fun r => hall r.succ)
      unfold rmin; split <;> grind

theorem thm_g8_sliding_min_window_margin_separation_and_scattered_ce :
    (∀ {L : Nat} (m_clean m_corr : Fin L → Rat) (w t0 : Nat) (c_clean c_err : Rat)
      (hwL : w ≤ L) (ht0 : t0 + w ≤ L),
      1 ≤ w → c_err < c_clean →
      (∀ i : Fin L, c_clean ≤ m_clean i) →
      (∀ j : Fin w, m_corr ⟨t0 + j.val, by omega⟩ ≤ c_err) →
      minWindowMargin m_corr w hwL ≤ c_err ∧
      c_clean ≤ minWindowMargin m_clean w hwL ∧
      minWindowMargin m_corr w hwL < minWindowMargin m_clean w hwL) ∧
    (let m_clean : Fin 20 → Rat := fun _ => 10
     let m_corr : Fin 20 → Rat := fun i => if 5 ≤ i.val ∧ i.val < 7 then -100 else 10
     orderStat m_corr 2 = 10 ∧
     orderStat m_clean 2 = 10 ∧
     minWindowMargin m_corr 2 (by decide) = -100 ∧
     minWindowMargin m_clean 2 (by decide) = 10) ∧
    (let m_scat : Fin 6 → Rat := fun i => if i.val = 0 ∨ i.val = 3 then 0 else 10
     let m_burst : Fin 6 → Rat := fun i => if i.val < 2 then 0 else 10
     minWindowMargin m_burst 2 (by decide) = 0 ∧
     minWindowMargin m_scat 2 (by decide) = 5 ∧
     minWindowMargin m_burst 2 (by decide) < minWindowMargin m_scat 2 (by decide)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro L m_clean m_corr w t0 c_clean c_err hwL ht0 hw hlt hclean hcorr
    have hw_pos : (0 : Rat) < (w : Rat) := natCast_lt_rat (a := 0) (by omega)
    have hcorr_le : minWindowMargin m_corr w hwL ≤ c_err := by
      unfold minWindowMargin
      let idx : Fin (L - w + 1) := ⟨t0, by omega⟩
      have h1 := minFinRat_le (n := L - w) (fun t : Fin (L - w + 1) => windowMean m_corr w t.val (by omega)) idx
      have h2 : windowMean m_corr w idx.val (show idx.val + w ≤ L by dsimp only [idx]; omega) ≤ c_err := by
        unfold windowMean
        rw [rat_div_le_iff hw_pos]
        have hsum : sumFin (fun j : Fin w => m_corr ⟨t0 + j.val, by omega⟩) ≤
            sumFin (fun _ : Fin w => c_err) := sumFin_le_sumFin hcorr
        rw [sumFin_const] at hsum
        dsimp only [idx]
        grind
      exact Rat.le_trans h1 h2
    have hclean_ge : c_clean ≤ minWindowMargin m_clean w hwL := by
      unfold minWindowMargin
      apply le_minFinRat
      intro t
      unfold windowMean
      rw [rat_le_div_iff hw_pos]
      have hsum : sumFin (fun _ : Fin w => c_clean) ≤
          sumFin (fun j : Fin w => m_clean ⟨t.val + j.val, by omega⟩) :=
        sumFin_le_sumFin (fun j => hclean _)
      rw [sumFin_const] at hsum
      grind
    exact ⟨hcorr_le, hclean_ge, by grind⟩
  · dsimp only
    let m_clean : Fin 20 → Rat := fun _ => 10
    let m_corr : Fin 20 → Rat := fun i => if 5 ≤ i.val ∧ i.val < 7 then -100 else 10
    let I : Fin 20 → Bool := fun i => decide (5 ≤ i.val ∧ i.val < 7)
    have hI2 : countTrue I = 2 := by decide
    have hord_corr : orderStat m_corr 2 = 10 := by
      apply thm_g8_global_quantile_localized_burst_blindness.2.2.2.1 m_corr I 2 10 (by omega) (by decide)
      · intro i hi; simp only [I, decide_eq_false_iff_not] at hi; simp [m_corr, hi]
      · intro i hi; simp only [I, decide_eq_true_eq] at hi; simp [m_corr, hi]; grind
    have hord_clean : orderStat m_clean 2 = 10 := by
      apply thm_g8_global_quantile_localized_burst_blindness.2.2.2.1 m_clean (fun _ => false) 2 10
        (by decide) (by decide) (fun _ _ => rfl) (fun _ h => by simp at h)
    have hmin_corr : minWindowMargin m_corr 2 (by decide) = -100 := by
      have hlo : -100 ≤ minWindowMargin m_corr 2 (by decide) := by
        unfold minWindowMargin
        apply le_minFinRat
        intro t
        unfold windowMean
        rw [rat_le_div_iff (by grind)]
        have hsum : sumFin (fun _ : Fin 2 => (-100 : Rat)) ≤
            sumFin (fun j : Fin 2 => m_corr ⟨t.val + j.val, by omega⟩) :=
          sumFin_le_sumFin (fun j => by
            dsimp only [m_corr]; split <;> grind)
        rw [sumFin_const] at hsum
        grind
      have hhi : minWindowMargin m_corr 2 (by decide) ≤ -100 := by
        unfold minWindowMargin
        have h1 := minFinRat_le (n := 20 - 2)
          (fun t : Fin (20 - 2 + 1) => windowMean m_corr 2 t.val (by omega)) ⟨5, by decide⟩
        have h2 : windowMean m_corr 2 5 (by decide) = -100 := by
          simp only [windowMean, sumFin, m_corr]; simp; grind
        grind
      grind
    have hmin_clean : minWindowMargin m_clean 2 (by decide) = 10 := by
      have hlo : 10 ≤ minWindowMargin m_clean 2 (by decide) := by
        unfold minWindowMargin
        apply le_minFinRat
        intro t; simp only [windowMean, sumFin, m_clean]; grind
      have hhi : minWindowMargin m_clean 2 (by decide) ≤ 10 := by
        unfold minWindowMargin
        have h1 := minFinRat_le (n := 20 - 2)
          (fun t : Fin (20 - 2 + 1) => windowMean m_clean 2 t.val (by omega)) ⟨0, by decide⟩
        have h2 : windowMean m_clean 2 0 (by decide) = 10 := by
          simp only [windowMean, sumFin, m_clean]; grind
        grind
      grind
    exact ⟨hord_corr, hord_clean, hmin_corr, hmin_clean⟩
  · dsimp only
    let m_scat : Fin 6 → Rat := fun i => if i.val = 0 ∨ i.val = 3 then 0 else 10
    let m_burst : Fin 6 → Rat := fun i => if i.val < 2 then 0 else 10
    have hburst : minWindowMargin m_burst 2 (by decide) = 0 := by
      have hlo : 0 ≤ minWindowMargin m_burst 2 (by decide) := by
        unfold minWindowMargin; apply le_minFinRat; intro t
        unfold windowMean; rw [rat_le_div_iff (by grind)]
        have hsum := sumFin_nonneg (f := fun j : Fin 2 => m_burst ⟨t.val + j.val, by omega⟩)
          (fun j => by dsimp only [m_burst]; split <;> grind)
        grind
      have hhi : minWindowMargin m_burst 2 (by decide) ≤ 0 := by
        unfold minWindowMargin
        have h1 := minFinRat_le (n := 6 - 2)
          (fun t : Fin (6 - 2 + 1) => windowMean m_burst 2 t.val (by omega)) ⟨0, by decide⟩
        have h2 : windowMean m_burst 2 0 (by decide) = 0 := by
          simp only [windowMean, sumFin, m_burst]; simp; grind
        grind
      grind
    have hscat : minWindowMargin m_scat 2 (by decide) = 5 := by
      have hlo : 5 ≤ minWindowMargin m_scat 2 (by decide) := by
        unfold minWindowMargin; apply le_minFinRat; intro t
        rcases t with ⟨tv, htv⟩
        have hcases : tv = 0 ∨ tv = 1 ∨ tv = 2 ∨ tv = 3 ∨ tv = 4 := by omega
        rcases hcases with rfl | rfl | rfl | rfl | rfl <;>
          (simp only [windowMean, sumFin, m_scat]; simp; grind)
      have hhi : minWindowMargin m_scat 2 (by decide) ≤ 5 := by
        unfold minWindowMargin
        have h1 := minFinRat_le (n := 6 - 2)
          (fun t : Fin (6 - 2 + 1) => windowMean m_scat 2 t.val (by omega)) ⟨0, by decide⟩
        have h2 : windowMean m_scat 2 0 (by decide) = 5 := by
          simp only [windowMean, sumFin, m_scat]; simp; grind
        grind
      grind
    refine ⟨hburst, hscat, by grind⟩

/-! ## Group 9 (`P5B-3`): `PoTAS` Exceedance-Quantile Affine Equivariance -/

private theorem wlsMean_affine {G : Nat} (w x : Fin G → Rat) (a b : Rat) (hw : 0 < sumFin w) :
    wlsMean w (fun i => a * x i + b) = a * wlsMean w x + b := by
  unfold wlsMean
  have hsum : sumFin (fun i => w i * (a * x i + b)) =
      a * sumFin (fun i => w i * x i) + b * sumFin w := by
    have h1 : sumFin (fun i => w i * (a * x i + b)) =
        sumFin (fun i => a * (w i * x i) + b * w i) :=
      sumFin_congr (fun i => by grind)
    rw [h1, sumFin_add, sumFin_mul_left, sumFin_mul_left]
  rw [hsum, rat_div_eq_iff (by grind)]
  have hcan := rat_div_mul_cancel (a := sumFin w) (b := sumFin (fun i => w i * x i)) (by grind)
  calc a * sumFin (fun i => w i * x i) + b * sumFin w
      = a * ((sumFin (fun i => w i * x i) / sumFin w) * sumFin w) + b * sumFin w := by rw [hcan]
    _ = (a * (sumFin (fun i => w i * x i) / sumFin w) + b) * sumFin w := by grind

private theorem wlsCov_affine {G : Nat} (w x : Fin G → Rat) (a b : Rat) (hw : 0 < sumFin w) :
    wlsCov w x (fun i => a * x i + b) = a * wlsVar w x := by
  unfold wlsCov wlsVar
  rw [wlsMean_affine w x a b hw]
  rw [← sumFin_mul_left]
  exact sumFin_congr (fun i => by grind)

theorem thm_g9_potas_exceedance_affine_equivariance :
    (∀ {M : Nat} (S : Fin (M + 1) → Rat) (N u a b : Rat),
      interpTailQuantile (fun r => a * S r + b) N u = a * interpTailQuantile S N u + b) ∧
    (∀ (skip : Nat) (N_A N_B u : Rat),
      0 < N_A → 0 < N_B → potasPLo skip N_A N_B ≤ u →
      (skip : Rat) ≤ u * N_A - (1 : Rat) / 2 ∧
      (skip : Rat) ≤ u * N_B - (1 : Rat) / 2) ∧
    (∀ {M : Nat} (N u c0 c1 : Rat),
      0 < N → (1 : Rat) / (2 * N) ≤ u → u ≤ ((M : Rat) + (1 : Rat) / 2) / N →
      interpTailQuantile (fun r : Fin (M + 1) => c0 - c1 * (((r.val : Rat) + (1 : Rat) / 2) / N)) N u =
        c0 - c1 * u) ∧
    (∀ {G : Nat} (w x : Fin G → Rat) (a b : Rat),
      0 < sumFin w → 0 < wlsVar w x →
      let y : Fin G → Rat := fun i => a * x i + b
      wlsSlope w x y = a ∧ wlsIntercept w x y = b) := by
  have hlin : ∀ {M : Nat} (N u c0 c1 : Rat),
      0 < N → (1 : Rat) / (2 * N) ≤ u → u ≤ ((M : Rat) + (1 : Rat) / 2) / N →
      interpTailQuantile (fun r : Fin (M + 1) => c0 - c1 * (((r.val : Rat) + (1 : Rat) / 2) / N)) N u =
        c0 - c1 * u := by
    intro M N u c0 c1 hN hlo hhi
    have h2N : 0 < 2 * N := by grind
    have hu_lo : (1 : Rat) / 2 ≤ u * N := by
      have h1 := (rat_div_le_iff h2N).mp hlo
      grind
    have hu_hi : u * N ≤ (M : Rat) + (1 : Rat) / 2 := (rat_le_div_iff hN).mp hhi
    have hpos_eq : rclamp (u * N - (1 : Rat) / 2) 0 (M : Rat) = u * N - (1 : Rat) / 2 := by
      unfold rclamp rmax rmin
      split <;> split <;> grind
    let pos : Rat := u * N - (1 : Rat) / 2
    have hpos_nn : 0 ≤ pos := by dsimp only [pos]; grind
    have hpos_leM : pos ≤ (M : Rat) := by dsimp only [pos]; grind
    have hfl_nn : (0 : Int) ≤ pos.floor := by
      have hlt := Rat.lt_floor_add_one pos
      have h1 : (0 : Rat) < ((pos.floor + 1 : Int) : Rat) := by grind
      have h2 : (0 : Int) < pos.floor + 1 := Rat.intCast_lt_intCast.mp h1
      omega
    have hfl_leM : pos.floor ≤ (M : Int) := by
      have hle : (pos.floor : Rat) ≤ pos := Rat.floor_le pos
      have hcastM : ((M : Int) : Rat) = (M : Rat) := rfl
      have h1 : (pos.floor : Rat) ≤ ((M : Int) : Rat) := by rw [hcastM]; exact Rat.le_trans hle hpos_leM
      exact Rat.intCast_le_intCast.mp h1
    have htoNat_eq : (pos.floor.toNat : Int) = pos.floor := Int.toNat_of_nonneg hfl_nn
    have htoNat_leM : pos.floor.toNat ≤ M := by omega
    have hloNat_eq : Nat.min pos.floor.toNat M = pos.floor.toNat := Nat.min_eq_left htoNat_leM
    unfold interpTailQuantile
    dsimp only
    rw [hpos_eq]
    change (1 - (pos - ((Nat.min pos.floor.toNat M : Nat) : Rat))) *
        (c0 - c1 * ((((Nat.min pos.floor.toNat M : Nat) : Rat) + 1 / 2) / N)) +
      (pos - ((Nat.min pos.floor.toNat M : Nat) : Rat)) *
        (c0 - c1 * ((((Nat.min (Nat.min pos.floor.toNat M + 1) M : Nat) : Rat) + 1 / 2) / N)) =
      c0 - c1 * u
    by_cases hM : pos.floor.toNat = M
    · have hpos_M : pos = (M : Rat) := by
        have hfl_le : (pos.floor : Rat) ≤ pos := Rat.floor_le pos
        have hflM : (pos.floor : Rat) = (M : Rat) := by
          have : (pos.floor : Int) = (M : Int) := by omega
          rw [this]; rfl
        grind
      have hlo_M : Nat.min pos.floor.toNat M = M := by rw [hM]; exact Nat.min_self M
      have hhi_M : Nat.min (M + 1) M = M := Nat.min_eq_right (Nat.le_succ M)
      rw [hlo_M, hhi_M, hpos_M]
      have hu_eq : ((M : Rat) + (1 : Rat) / 2) / N = u := by
        rw [rat_div_eq_iff (by grind : N ≠ 0)]
        dsimp only [pos] at hpos_M
        grind
      rw [hu_eq]
      grind
    · have hltM : pos.floor.toNat < M := by omega
      have hhi_eq : Nat.min (pos.floor.toNat + 1) M = pos.floor.toNat + 1 :=
        Nat.min_eq_left (by omega)
      rw [hloNat_eq, hhi_eq]
      have hk1 : ((pos.floor.toNat + 1 : Nat) : Rat) = (pos.floor.toNat : Rat) + 1 := by grind
      rw [hk1]
      have huN : (pos + (1 : Rat) / 2) / N = u := by
        rw [rat_div_eq_iff (by grind : N ≠ 0)]
        dsimp only [pos]; grind
      have hlin_comb : (1 - (pos - (pos.floor.toNat : Rat))) * (((pos.floor.toNat : Rat) + 1 / 2) / N) +
          (pos - (pos.floor.toNat : Rat)) * (((pos.floor.toNat : Rat) + 1 + 1 / 2) / N) =
          (pos + (1 : Rat) / 2) / N := by
        rw [Rat.div_def, Rat.div_def, Rat.div_def]; grind
      calc (1 - (pos - (pos.floor.toNat : Rat))) * (c0 - c1 * (((pos.floor.toNat : Rat) + 1 / 2) / N)) +
            (pos - (pos.floor.toNat : Rat)) * (c0 - c1 * (((pos.floor.toNat : Rat) + 1 + 1 / 2) / N))
          = c0 - c1 * ((1 - (pos - (pos.floor.toNat : Rat))) * (((pos.floor.toNat : Rat) + 1 / 2) / N) +
              (pos - (pos.floor.toNat : Rat)) * (((pos.floor.toNat : Rat) + 1 + 1 / 2) / N)) := by grind
        _ = c0 - c1 * ((pos + (1 : Rat) / 2) / N) := by rw [hlin_comb]
        _ = c0 - c1 * u := by rw [huN]
  have hwls : ∀ {G : Nat} (w x : Fin G → Rat) (a b : Rat),
      0 < sumFin w → 0 < wlsVar w x →
      let y : Fin G → Rat := fun i => a * x i + b
      wlsSlope w x y = a ∧ wlsIntercept w x y = b := by
    intro G w x a b hw hvar y
    have hsl : wlsSlope w x y = a := by
      unfold wlsSlope y
      rw [wlsCov_affine w x a b hw, rat_div_eq_iff (by grind)]
    have hint : wlsIntercept w x y = b := by
      unfold wlsIntercept
      rw [hsl]
      dsimp only [y]
      rw [wlsMean_affine w x a b hw]
      grind
    exact ⟨hsl, hint⟩
  refine ⟨?_, ?_, hlin, hwls⟩
  · intro M S N u a b
    unfold interpTailQuantile
    dsimp only
    grind
  · intro skip N_A N_B u hA hB hplo
    have hmin_pos : 0 < rmin N_A N_B := by unfold rmin; split <;> grind
    have hmin_leA : rmin N_A N_B ≤ N_A := by unfold rmin; split <;> grind
    have hmin_leB : rmin N_A N_B ≤ N_B := by unfold rmin; split <;> grind
    unfold potasPLo at hplo
    have h1 := (rat_div_le_iff hmin_pos).mp hplo
    have hu_nn : 0 ≤ u := by
      have hpos : 0 < ((skip : Rat) + (1 : Rat) / 2) / rmin N_A N_B :=
        rat_div_pos (by grind) hmin_pos
      grind
    have hA' : u * rmin N_A N_B ≤ u * N_A := by
      have hm := Rat.mul_nonneg hu_nn (b := N_A - rmin N_A N_B) (by grind); grind
    have hB' : u * rmin N_A N_B ≤ u * N_B := by
      have hm := Rat.mul_nonneg hu_nn (b := N_B - rmin N_A N_B) (by grind); grind
    constructor <;> grind

private theorem wlsVar_pos_of_two_ne {G : Nat} (w x : Fin G → Rat) (i j : Fin G)
    (hw : ∀ r, 0 < w r) (hne : x i ≠ x j) : 0 < wlsVar w x := by
  unfold wlsVar
  dsimp only
  rw [← sumFin_const_zero (n := G)]
  apply sumFin_lt_sumFin_of_exists
  · intro r
    have hsq := sq_nonneg (x r - wlsMean w x)
    have hwr : 0 ≤ w r := by have := hw r; grind
    have hm := Rat.mul_nonneg hwr hsq
    grind
  · by_cases hi : x i = wlsMean w x
    · refine ⟨j, ?_⟩
      have hjne : x j - wlsMean w x ≠ 0 := by grind
      have hsq := sq_pos_of_ne_zero hjne
      have hm := Rat.mul_pos (hw j) hsq
      grind
    · refine ⟨i, ?_⟩
      have hine : x i - wlsMean w x ≠ 0 := by grind
      have hsq := sq_pos_of_ne_zero hine
      have hm := Rat.mul_pos (hw i) hsq
      grind

theorem thm_g9_potas_raw_rank_matching_failure_ce :
    (∀ {G : Nat} (w : Fin G → Rat) (N_A N_B : Rat),
      0 < N_A → 0 < N_B → N_A ≠ N_B →
      let x_rank : Fin G → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / N_A
      let y_rank : Fin G → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / N_B
      0 < sumFin w → 0 < wlsVar w x_rank →
      wlsSlope w x_rank y_rank = N_A / N_B ∧
      wlsSlope w x_rank y_rank ≠ 1 ∧
      wlsIntercept w x_rank y_rank = 1 - N_A / N_B ∧
      wlsIntercept w x_rank y_rank ≠ 0) ∧
    (let w : Fin 4 → Rat := fun _ => 1
     let x_raw : Fin 4 → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / 1000
     let y_raw : Fin 4 → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / 100
     let u_grid : Fin 4 → Rat := fun m => ((m.val + 1 : Nat) : Rat) / 100
     let S_A : Fin 41 → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / 1000
     let S_B : Fin 10 → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / 100
     let x_potas : Fin 4 → Rat := fun m => interpTailQuantile S_A 1000 (u_grid m)
     let y_potas : Fin 4 → Rat := fun m => interpTailQuantile S_B 100 (u_grid m)
     wlsSlope w x_raw y_raw = 10 ∧
     wlsIntercept w x_raw y_raw = -9 ∧
     wlsSlope w x_potas y_potas = 1 ∧
     wlsIntercept w x_potas y_potas = 0) := by
  have hraw : ∀ {G : Nat} (w : Fin G → Rat) (N_A N_B : Rat),
      0 < N_A → 0 < N_B → N_A ≠ N_B →
      let x_rank : Fin G → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / N_A
      let y_rank : Fin G → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / N_B
      0 < sumFin w → 0 < wlsVar w x_rank →
      wlsSlope w x_rank y_rank = N_A / N_B ∧
      wlsSlope w x_rank y_rank ≠ 1 ∧
      wlsIntercept w x_rank y_rank = 1 - N_A / N_B ∧
      wlsIntercept w x_rank y_rank ≠ 0 := by
    intro G w N_A N_B hA hB hne x_rank y_rank hw hvar
    have hy_eq : y_rank = fun r => (N_A / N_B) * x_rank r + (1 - N_A / N_B) := by
      funext r
      dsimp only [x_rank, y_rank]
      have hcan : (N_A / N_B) * (((r.val : Rat) + (1 : Rat) / 2) / N_A) =
          ((r.val : Rat) + (1 : Rat) / 2) / N_B := by
        rw [Rat.div_def, Rat.div_def, Rat.div_def]
        have h1 : N_A * N_A⁻¹ = 1 := Rat.mul_inv_cancel N_A (by grind)
        calc N_A * N_B⁻¹ * (((r.val : Rat) + 1 / 2) * N_A⁻¹)
            = (N_A * N_A⁻¹) * (((r.val : Rat) + 1 / 2) * N_B⁻¹) := by grind
          _ = 1 * (((r.val : Rat) + 1 / 2) * N_B⁻¹) := by rw [h1]
          _ = ((r.val : Rat) + 1 / 2) * N_B⁻¹ := by grind
      grind
    rw [hy_eq]
    have hrec := thm_g9_potas_exceedance_affine_equivariance.2.2.2 w x_rank (N_A / N_B) (1 - N_A / N_B) hw hvar
    have hne1 : N_A / N_B ≠ 1 := by
      intro heq
      have := (rat_div_eq_iff (by grind : N_B ≠ 0)).mp heq
      grind
    exact ⟨hrec.1, by rw [hrec.1]; exact hne1, hrec.2, by rw [hrec.2]; grind⟩
  refine ⟨hraw, ?_⟩
  dsimp only
  let w : Fin 4 → Rat := fun _ => 1
  let x_raw : Fin 4 → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / 1000
  let y_raw : Fin 4 → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / 100
  let u_grid : Fin 4 → Rat := fun m => ((m.val + 1 : Nat) : Rat) / 100
  let S_A : Fin 41 → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / 1000
  let S_B : Fin 10 → Rat := fun r => 1 - ((r.val : Rat) + (1 : Rat) / 2) / 100
  let x_potas : Fin 4 → Rat := fun m => interpTailQuantile S_A 1000 (u_grid m)
  let y_potas : Fin 4 → Rat := fun m => interpTailQuantile S_B 100 (u_grid m)
  have hw_pos : 0 < sumFin w := by
    have h4 := sumFin_const (n := 4) (1 : Rat)
    dsimp only [w]; rw [h4]; grind
  have hvar_raw : 0 < wlsVar w x_raw := by
    apply wlsVar_pos_of_two_ne w x_raw ⟨0, by decide⟩ ⟨1, by decide⟩
    · intro _; dsimp only [w]; grind
    · dsimp only [x_raw]; grind
  have hraw_inst := hraw w 1000 100 (by grind) (by grind) (by grind) hw_pos hvar_raw
  have hx_eq : x_potas = fun m => 1 - u_grid m := by
    funext m
    have hm_lt : m.val < 4 := m.isLt
    have hlo : (1 : Rat) / (2 * 1000) ≤ u_grid m := by
      dsimp only [u_grid]
      have h1 : ((1 : Nat) : Rat) ≤ ((m.val + 1 : Nat) : Rat) := natCast_le_rat (by omega)
      grind
    have hhi : u_grid m ≤ (((40 : Nat) : Rat) + (1 : Rat) / 2) / 1000 := by
      dsimp only [u_grid]
      have h4 : ((m.val + 1 : Nat) : Rat) ≤ ((4 : Nat) : Rat) := natCast_le_rat (by omega)
      grind
    have hSA : S_A = fun r : Fin (40 + 1) => 1 - 1 * (((r.val : Rat) + (1 : Rat) / 2) / 1000) := by
      funext r; dsimp only [S_A]; grind
    have hSA_q := congrArg (fun S => interpTailQuantile S 1000 (u_grid m)) hSA
    have hlin := thm_g9_potas_exceedance_affine_equivariance.2.2.1 (M := 40) 1000 (u_grid m) 1 1
      (by grind) hlo hhi
    change interpTailQuantile S_A 1000 (u_grid m) = 1 - u_grid m
    rw [hSA_q, hlin]
    grind
  have hy_eq : y_potas = fun m => 1 * (1 - u_grid m) + 0 := by
    funext m
    have hm_lt : m.val < 4 := m.isLt
    have hlo : (1 : Rat) / (2 * 100) ≤ u_grid m := by
      dsimp only [u_grid]
      have h1 : ((1 : Nat) : Rat) ≤ ((m.val + 1 : Nat) : Rat) := natCast_le_rat (by omega)
      grind
    have hhi : u_grid m ≤ (((9 : Nat) : Rat) + (1 : Rat) / 2) / 100 := by
      dsimp only [u_grid]
      have h4 : ((m.val + 1 : Nat) : Rat) ≤ ((4 : Nat) : Rat) := natCast_le_rat (by omega)
      grind
    have hSB : S_B = fun r : Fin (9 + 1) => 1 - 1 * (((r.val : Rat) + (1 : Rat) / 2) / 100) := by
      funext r; dsimp only [S_B]; grind
    have hSB_q := congrArg (fun S => interpTailQuantile S 100 (u_grid m)) hSB
    have hlin := thm_g9_potas_exceedance_affine_equivariance.2.2.1 (M := 9) 100 (u_grid m) 1 1
      (by grind) hlo hhi
    change interpTailQuantile S_B 100 (u_grid m) = 1 * (1 - u_grid m) + 0
    rw [hSB_q, hlin]
    grind
  have hvar_u : 0 < wlsVar w (fun m => 1 - u_grid m) := by
    apply wlsVar_pos_of_two_ne w (fun m => 1 - u_grid m) ⟨0, by decide⟩ ⟨1, by decide⟩
    · intro _; dsimp only [w]; grind
    · dsimp only [u_grid]; grind
  have hpotas_base := thm_g9_potas_exceedance_affine_equivariance.2.2.2 w (fun m => 1 - u_grid m) 1 0 hw_pos hvar_u
  have hpotas_slope : wlsSlope w x_potas y_potas = 1 := by
    have h1 := congrArg (fun x => wlsSlope w x y_potas) hx_eq
    have h2 := congrArg (fun y => wlsSlope w (fun m => 1 - u_grid m) y) hy_eq
    rw [h1, h2]
    exact hpotas_base.1
  have hpotas_int : wlsIntercept w x_potas y_potas = 0 := by
    have h1 := congrArg (fun x => wlsIntercept w x y_potas) hx_eq
    have h2 := congrArg (fun y => wlsIntercept w (fun m => 1 - u_grid m) y) hy_eq
    rw [h1, h2]
    exact hpotas_base.2
  refine ⟨by rw [hraw_inst.1]; grind, by rw [hraw_inst.2.2.1]; grind, hpotas_slope, hpotas_int⟩

/-! ## Group 10 (`P6B`): Hyperbolic-Aging `BoPF` & Heterogeneous Comparative-Advantage Makespan -/

theorem thm_g10_hyperbolic_aging_bopf_starvation_freedom :
    (∀ e1 e2 e_min α w : Rat,
      e_min ≤ e1 → e1 < e2 → 0 < α → (e2 - e_min) / α ≤ w →
      linAge e1 e_min α w = e_min ∧ linAge e2 e_min α w = e_min) ∧
    (∀ e1 e2 T w : Rat,
      0 < e1 → e1 < e2 → 0 < T → 0 ≤ w →
      0 < hypAge e1 T w ∧ hypAge e1 T w < hypAge e2 T w) ∧
    (∀ e T w1 w2 : Rat,
      0 < e → 0 < T → 0 ≤ w1 → w1 < w2 →
      hypAge e T w2 < hypAge e T w1) ∧
    (∀ e_small e_big T w : Rat,
      0 < e_small → e_small < e_big → 0 < T → 0 ≤ w →
      (hypAge e_big T w < hypAge e_small T 0 ↔ T * (e_big / e_small - 1) < w)) ∧
    (∀ (jumps max_jumps j_fresh : Nat) (w w_fresh max_wait : Rat),
      ((0 < max_jumps ∧ max_jumps ≤ jumps) ∨ (0 < max_wait ∧ max_wait ≤ w)) →
      ¬ (0 < max_jumps ∧ max_jumps ≤ j_fresh) →
      ¬ (0 < max_wait ∧ max_wait ≤ w_fresh) →
      bopfBand jumps max_jumps w max_wait = 0 ∧
      bopfBand j_fresh max_jumps w_fresh max_wait = 1 ∧
      bopfBand jumps max_jumps w max_wait < bopfBand j_fresh max_jumps w_fresh max_wait) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro e1 e2 e_min α w _ h12 hα hw
    have hmul : e2 - e_min ≤ w * α := (rat_div_le_iff hα).mp hw
    unfold linAge rmax
    constructor <;> split <;> grind
  · intro e1 e2 T w he1 h12 hT hw
    have hden : 0 < 1 + w / T := by have := rat_div_nonneg hw hT; grind
    unfold hypAge
    refine ⟨rat_div_pos he1 hden, ?_⟩
    rw [rat_div_lt_iff hden, rat_div_mul_cancel (by grind)]
    exact h12
  · intro e T w1 w2 he hT hw1 h12
    have hw2 : 0 ≤ w2 := by grind
    have hd1 : 0 < 1 + w1 / T := by have := rat_div_nonneg hw1 hT; grind
    have hdlt : 1 + w1 / T < 1 + w2 / T := by
      have hdiv : w1 / T < w2 / T := by rw [rat_div_lt_iff hT, rat_div_mul_cancel (by grind)]; exact h12
      grind
    unfold hypAge
    exact rat_div_lt_div_of_lt he hd1 hdlt
  · intro e_small e_big T w hes hsb hT hw
    have hden : 0 < 1 + w / T := by have := rat_div_nonneg hw hT; grind
    have h0 : hypAge e_small T 0 = e_small := by
      unfold hypAge
      have hzero : (0 : Rat) / T = 0 := by rw [Rat.div_def]; grind
      rw [hzero]
      have h1 : (1 : Rat) + 0 = 1 := by grind
      rw [h1, Rat.div_def]; grind
    rw [h0]
    unfold hypAge
    rw [rat_div_lt_iff hden]
    have hcanT : T * (w / T) = w := rat_mul_div_cancel (by grind)
    have hcanS : (e_big / e_small) * e_small = e_big := rat_div_mul_cancel (by grind)
    constructor
    · intro hlt
      have hdiv : e_big / e_small - 1 < w / T := by
        have h1 : e_big / e_small < 1 + w / T := (rat_div_lt_iff hes).mpr (by grind)
        grind
      have hm := Rat.mul_pos hT (b := w / T - (e_big / e_small - 1)) (by grind)
      grind
    · intro hlt
      have h1 : e_big / e_small - 1 < w / T := (rat_lt_div_iff hT).mpr (by grind)
      have h2 : e_big / e_small < 1 + w / T := by grind
      have h3 := (rat_div_lt_iff hes).mp h2
      grind
  · intro jumps max_jumps j_fresh w w_fresh max_wait htrig hfj hfw
    unfold bopfBand
    have hc2 : ¬ ((0 < max_jumps ∧ max_jumps ≤ j_fresh) ∨ (0 < max_wait ∧ max_wait ≤ w_fresh)) := by
      intro hor
      cases hor with
      | inl h => exact hfj h
      | inr h => exact hfw h
    simp [htrig, hc2]

private theorem sumFin_update : {N : Nat} → (f : Fin N → Rat) → (t : Fin N) → (v : Rat) →
    sumFin (fun r => if r = t then v else f r) = sumFin f + (v - f t)
  | 0, _, t, _ => Fin.elim0 t
  | n + 1, f, t, v => by
      cases t using Fin.cases with
      | zero =>
          simp only [sumFin, ↓reduceIte]
          have htail : sumFin (fun r : Fin n => if r.succ = 0 then v else f r.succ) =
              sumFin (fun r : Fin n => f r.succ) :=
            sumFin_congr (fun r => by simp [Fin.succ_ne_zero])
          rw [htail]; grind
      | succ t' =>
          simp only [sumFin]
          have h0ne : (0 : Fin (n + 1)) ≠ t'.succ := Ne.symm (Fin.succ_ne_zero t')
          simp only [h0ne, ↓reduceIte]
          have htail : sumFin (fun r : Fin n => if r.succ = t'.succ then v else f r.succ) =
              sumFin (fun r : Fin n => if r = t' then v else f r.succ) :=
            sumFin_congr (fun r => by
              by_cases h : r = t'
              · subst h; simp
              · have hs : r.succ ≠ t'.succ := fun hs => h (Fin.succ_inj.mp hs)
                simp [h, hs])
          rw [htail, sumFin_update (fun r : Fin n => f r.succ) t' v]
          grind

private theorem sumFin_update2 {N : Nat} (f : Fin N → Rat) {i j : Fin N} (hij : i ≠ j) (vi vj : Rat) :
    sumFin (fun r => if r = i then vi else if r = j then vj else f r) =
      sumFin f + (vi - f i) + (vj - f j) := by
  let g : Fin N → Rat := fun r => if r = j then vj else f r
  have h1 : sumFin (fun r => if r = i then vi else g r) = sumFin g + (vi - g i) :=
    sumFin_update g i vi
  have h2 : sumFin g = sumFin f + (vj - f j) := sumFin_update f j vj
  have hgi : g i = f i := by dsimp only [g]; simp [hij]
  rw [h2, hgi] at h1
  calc sumFin (fun r => if r = i then vi else if r = j then vj else f r)
      = sumFin (fun r => if r = i then vi else g r) := rfl
    _ = sumFin f + (vj - f j) + (vi - f i) := h1
    _ = sumFin f + (vi - f i) + (vj - f j) := by grind

private theorem inversion_free_bool_eq_prefix : {N : Nat} → (x : Fin N → Rat) →
    (∀ i, x i = 0 ∨ x i = 1) →
    (∀ i j : Fin N, i.val < j.val → x i = 1 ∨ x j = 0) →
    ∃ k : Nat, k ≤ N ∧ ∀ i : Fin N, x i = prefixAssign N k i
  | 0, _, _, _ => ⟨0, Nat.le_refl 0, fun i => Fin.elim0 i⟩
  | n + 1, x, hbool, hinv => by
      cases hbool 0 with
      | inl hx0 =>
          refine ⟨0, Nat.zero_le _, ?_⟩
          intro i
          unfold prefixAssign
          simp only [Nat.not_lt_zero, ↓reduceIte]
          cases i using Fin.cases with
          | zero => exact hx0
          | succ r =>
              have h := hinv 0 r.succ (by simp)
              cases h with
              | inl h1 => grind
              | inr h0 => exact h0
      | inr hx1 =>
          have ih := inversion_free_bool_eq_prefix (N := n) (fun r => x r.succ)
            (fun r => hbool r.succ) (fun i j hij => hinv i.succ j.succ (by simp; omega))
          obtain ⟨k, hk, hxeq⟩ := ih
          refine ⟨k + 1, by omega, ?_⟩
          intro i
          unfold prefixAssign
          cases i using Fin.cases with
          | zero => simp [hx1]
          | succ r =>
              have hr := hxeq r
              unfold prefixAssign at hr
              by_cases hlt : r.val < k
              · simp [hlt] at hr ⊢; exact hr
              · simp [hlt] at hr ⊢; exact hr

theorem thm_g10_hetero_comparative_advantage_fractional_prefix_suffix :
    (∀ {N : Nat} (cA cG x : Fin N → Rat),
      (∀ i, 0 < cA i ∧ 0 < cG i) →
      (∀ i j : Fin N, i.val < j.val → cG j / cA j < cG i / cA i) →
      IsValidFrac x →
      (∀ x' : Fin N → Rat, IsValidFrac x' → heteroMakespan cA cG x ≤ heteroMakespan cA cG x') →
      ∀ i j : Fin N, i.val < j.val → x i = 1 ∨ x j = 0) ∧
    (∀ {N : Nat} (cA cG x : Fin N → Rat),
      (∀ i, 0 < cA i ∧ 0 < cG i) →
      IsValidFrac x →
      (∀ i j : Fin N, i.val < j.val → x i = 1 ∨ x j = 0) →
      (∃ k : Nat, k ≤ N ∧
        heteroMakespan cA cG (prefixAssign N k) = heteroMakespan cA cG x) ∨
      (∃ k : Fin N,
        rmin (heteroMakespan cA cG (prefixAssign N k.val))
          (heteroMakespan cA cG (prefixAssign N (k.val + 1))) ≤
          heteroMakespan cA cG x + rmin (cA k) (cG k))) := by
  refine ⟨?_, ?_⟩
  · intro N cA cG x hpos hca hval hopt i j hij
    apply Classical.byContradiction
    intro hnot
    have hxi_lt : x i < 1 := by have := (hval i).2; grind
    have hxj_pos : 0 < x j := by have := (hval j).1; grind
    have hne : i ≠ j := by intro heq; subst heq; omega
    have hcAi : 0 < cA i := (hpos i).1
    have hcGi : 0 < cG i := (hpos i).2
    have hcAj : 0 < cA j := (hpos j).1
    have hcGj : 0 < cG j := (hpos j).2
    have hratio : cG j / cA j < cG i / cA i := hca i j hij
    have hcross : cG j * cA i < cG i * cA j :=
      (rat_div_lt_div_iff hcAj hcAi).mp hratio
    let δ1 : Rat := rmin ((1 - x i) * cA i) (x j * cA j)
    have hδ1_pos : 0 < δ1 := by
      have h1 := Rat.mul_pos (a := 1 - x i) (b := cA i) (by grind) hcAi
      have h2 := Rat.mul_pos hxj_pos hcAj
      unfold δ1 rmin; split <;> grind
    let x1 : Fin N → Rat := fun r =>
      if r = i then x i + δ1 / cA i else if r = j then x j - δ1 / cA j else x r
    have hx1_val : IsValidFrac x1 := by
      intro r
      dsimp only [x1]
      by_cases hri : r = i
      · simp only [hri, ↓reduceIte]
        have hd_nn : 0 ≤ δ1 / cA i := rat_div_nonneg (by grind) hcAi
        have hd_le : δ1 / cA i ≤ 1 - x i := by
          rw [rat_div_le_iff hcAi]; unfold δ1 rmin; split <;> grind
        have := hval i; grind
      · simp only [hri, ↓reduceIte]
        by_cases hrj : r = j
        · simp only [hrj, ↓reduceIte]
          have hd_nn : 0 ≤ δ1 / cA j := rat_div_nonneg (by grind) hcAj
          have hd_le : δ1 / cA j ≤ x j := by
            rw [rat_div_le_iff hcAj]; unfold δ1 rmin; split <;> grind
          have := hval j; grind
        · simp only [hrj, ↓reduceIte]; exact hval r
    have hloadA1 : loadA cA x1 = loadA cA x := by
      unfold loadA
      have hcongr : sumFin (fun r => x1 r * cA r) =
          sumFin (fun r => if r = i then (x i + δ1 / cA i) * cA i
            else if r = j then (x j - δ1 / cA j) * cA j else x r * cA r) :=
        sumFin_congr (fun r => by
          dsimp only [x1]
          by_cases h1 : r = i
          · rw [h1]; simp
          · by_cases h2 : r = j
            · rw [h2]; simp [hne.symm]
            · simp [h1, h2])
      rw [hcongr, sumFin_update2 (fun r => x r * cA r) hne]
      have hci : (δ1 / cA i) * cA i = δ1 := rat_div_mul_cancel (by grind)
      have hcj : (δ1 / cA j) * cA j = δ1 := rat_div_mul_cancel (by grind)
      grind
    have hloadG1 : loadG cG x1 < loadG cG x := by
      unfold loadG
      have hcongr : sumFin (fun r => (1 - x1 r) * cG r) =
          sumFin (fun r => if r = i then (1 - (x i + δ1 / cA i)) * cG i
            else if r = j then (1 - (x j - δ1 / cA j)) * cG j else (1 - x r) * cG r) :=
        sumFin_congr (fun r => by
          dsimp only [x1]
          by_cases h1 : r = i
          · rw [h1]; simp
          · by_cases h2 : r = j
            · rw [h2]; simp [hne.symm]
            · simp [h1, h2])
      rw [hcongr, sumFin_update2 (fun r => (1 - x r) * cG r) hne]
      have hdiff : (δ1 / cA j) * cG j < (δ1 / cA i) * cG i := by
        have hre1 : (δ1 / cA j) * cG j = δ1 * (cG j / cA j) := by rw [Rat.div_def, Rat.div_def]; grind
        have hre2 : (δ1 / cA i) * cG i = δ1 * (cG i / cA i) := by rw [Rat.div_def, Rat.div_def]; grind
        rw [hre1, hre2]
        have hm := Rat.mul_pos hδ1_pos (b := cG i / cA i - cG j / cA j) (by grind)
        grind
      grind
    let δ2 : Rat := rmin ((1 - x i) * cG i) (x j * cG j)
    have hδ2_pos : 0 < δ2 := by
      have h1 := Rat.mul_pos (a := 1 - x i) (b := cG i) (by grind) hcGi
      have h2 := Rat.mul_pos hxj_pos hcGj
      unfold δ2 rmin; split <;> grind
    let x2 : Fin N → Rat := fun r =>
      if r = i then x i + δ2 / cG i else if r = j then x j - δ2 / cG j else x r
    have hx2_val : IsValidFrac x2 := by
      intro r
      dsimp only [x2]
      by_cases hri : r = i
      · simp only [hri, ↓reduceIte]
        have hd_nn : 0 ≤ δ2 / cG i := rat_div_nonneg (by grind) hcGi
        have hd_le : δ2 / cG i ≤ 1 - x i := by
          rw [rat_div_le_iff hcGi]; unfold δ2 rmin; split <;> grind
        have := hval i; grind
      · simp only [hri, ↓reduceIte]
        by_cases hrj : r = j
        · simp only [hrj, ↓reduceIte]
          have hd_nn : 0 ≤ δ2 / cG j := rat_div_nonneg (by grind) hcGj
          have hd_le : δ2 / cG j ≤ x j := by
            rw [rat_div_le_iff hcGj]; unfold δ2 rmin; split <;> grind
          have := hval j; grind
        · simp only [hrj, ↓reduceIte]; exact hval r
    have hloadG2 : loadG cG x2 = loadG cG x := by
      unfold loadG
      have hcongr : sumFin (fun r => (1 - x2 r) * cG r) =
          sumFin (fun r => if r = i then (1 - (x i + δ2 / cG i)) * cG i
            else if r = j then (1 - (x j - δ2 / cG j)) * cG j else (1 - x r) * cG r) :=
        sumFin_congr (fun r => by
          dsimp only [x2]
          by_cases h1 : r = i
          · rw [h1]; simp
          · by_cases h2 : r = j
            · rw [h2]; simp [hne.symm]
            · simp [h1, h2])
      rw [hcongr, sumFin_update2 (fun r => (1 - x r) * cG r) hne]
      have hci : (δ2 / cG i) * cG i = δ2 := rat_div_mul_cancel (by grind)
      have hcj : (δ2 / cG j) * cG j = δ2 := rat_div_mul_cancel (by grind)
      grind
    have hloadA2 : loadA cA x2 < loadA cA x := by
      unfold loadA
      have hcongr : sumFin (fun r => x2 r * cA r) =
          sumFin (fun r => if r = i then (x i + δ2 / cG i) * cA i
            else if r = j then (x j - δ2 / cG j) * cA j else x r * cA r) :=
        sumFin_congr (fun r => by
          dsimp only [x2]
          by_cases h1 : r = i
          · rw [h1]; simp
          · by_cases h2 : r = j
            · rw [h2]; simp [hne.symm]
            · simp [h1, h2])
      rw [hcongr, sumFin_update2 (fun r => x r * cA r) hne]
      have hinv_ratio : cA i / cG i < cA j / cG j :=
        (rat_div_lt_div_iff hcGi hcGj).mpr (by grind)
      have hdiff : (δ2 / cG i) * cA i < (δ2 / cG j) * cA j := by
        have hre1 : (δ2 / cG i) * cA i = δ2 * (cA i / cG i) := by rw [Rat.div_def, Rat.div_def]; grind
        have hre2 : (δ2 / cG j) * cA j = δ2 * (cA j / cG j) := by rw [Rat.div_def, Rat.div_def]; grind
        rw [hre1, hre2]
        have hm := Rat.mul_pos hδ2_pos (b := cA j / cG j - cA i / cG i) (by grind)
        grind
      grind
    let xm : Fin N → Rat := fun r => (x1 r + x2 r) / 2
    have hxm_val : IsValidFrac xm := by
      intro r; dsimp only [xm]; have := hx1_val r; have := hx2_val r; grind
    have hloadAm : loadA cA xm = (loadA cA x1 + loadA cA x2) / 2 := by
      unfold loadA xm
      have h1 : sumFin (fun r => (x1 r + x2 r) / 2 * cA r) =
          sumFin (fun r => ((1 : Rat) / 2) * (x1 r * cA r + x2 r * cA r)) :=
        sumFin_congr (fun r => by grind)
      rw [h1, sumFin_mul_left, sumFin_add]; grind
    have hloadGm : loadG cG xm = (loadG cG x1 + loadG cG x2) / 2 := by
      unfold loadG xm
      have h1 : sumFin (fun r => (1 - (x1 r + x2 r) / 2) * cG r) =
          sumFin (fun r => ((1 : Rat) / 2) * ((1 - x1 r) * cG r + (1 - x2 r) * cG r)) :=
        sumFin_congr (fun r => by grind)
      rw [h1, sumFin_mul_left, sumFin_add]; grind
    have hms_lt : heteroMakespan cA cG xm < heteroMakespan cA cG x := by
      unfold heteroMakespan rmax
      split <;> split <;> grind
    have hms_ge := hopt xm hxm_val
    grind
  · intro N cA cG x hpos hval hinv
    cases Classical.em (∃ k : Fin N, 0 < x k ∧ x k < 1) with
    | inr hno =>
        have hbool : ∀ i : Fin N, x i = 0 ∨ x i = 1 := by
          intro i
          have hv := hval i
          by_cases h0 : x i = 0
          · exact Or.inl h0
          · by_cases h1 : x i = 1
            · exact Or.inr h1
            · exact False.elim (hno ⟨i, by grind, by grind⟩)
        obtain ⟨k, hk, hxeq⟩ := inversion_free_bool_eq_prefix x hbool hinv
        refine Or.inl ⟨k, hk, ?_⟩
        have hf : prefixAssign N k = x := funext (fun i => (hxeq i).symm)
        rw [hf]
    | inl hfrac =>
        obtain ⟨k, hk0, hk1⟩ := hfrac
        refine Or.inr ⟨k, ?_⟩
        have hlt_one : ∀ i : Fin N, i.val < k.val → x i = 1 := by
          intro i hi
          cases hinv i k hi with
          | inl h1 => exact h1
          | inr h0 => grind
        have hgt_zero : ∀ i : Fin N, k.val < i.val → x i = 0 := by
          intro i hi
          cases hinv k i hi with
          | inl h1 => grind
          | inr h0 => exact h0
        have hlo_eq : prefixAssign N k.val = fun r => if r = k then 0 else x r := by
          funext r
          unfold prefixAssign
          by_cases hrk : r = k
          · subst hrk; simp
          · simp only [hrk, ↓reduceIte]
            by_cases hlt : r.val < k.val
            · simp [hlt, hlt_one r hlt]
            · have hgt : k.val < r.val := by
                have hne : r.val ≠ k.val := fun h => hrk (Fin.ext h)
                omega
              simp [hlt, hgt_zero r hgt]
        have hhi_eq : prefixAssign N (k.val + 1) = fun r => if r = k then 1 else x r := by
          funext r
          unfold prefixAssign
          by_cases hrk : r = k
          · subst hrk; simp
          · simp only [hrk, ↓reduceIte]
            by_cases hlt : r.val < k.val + 1
            · have hlt' : r.val < k.val := by
                have hne : r.val ≠ k.val := fun h => hrk (Fin.ext h)
                omega
              simp [hlt, hlt_one r hlt']
            · have hgt : k.val < r.val := by omega
              simp [hlt, hgt_zero r hgt]
        have hcAk : 0 < cA k := (hpos k).1
        have hcGk : 0 < cG k := (hpos k).2
        have hlo_A : loadA cA (prefixAssign N k.val) ≤ loadA cA x := by
          rw [hlo_eq]; unfold loadA
          have hc : sumFin (fun r => (if r = k then (0 : Rat) else x r) * cA r) =
              sumFin (fun r => if r = k then 0 else x r * cA r) :=
            sumFin_congr (fun r => by split <;> simp)
          rw [hc, sumFin_update]
          have hm := Rat.mul_pos hk0 hcAk
          grind
        have hlo_G : loadG cG (prefixAssign N k.val) ≤ loadG cG x + cG k := by
          rw [hlo_eq]; unfold loadG
          have hc : sumFin (fun r => (1 - (if r = k then (0 : Rat) else x r)) * cG r) =
              sumFin (fun r => if r = k then cG k else (1 - x r) * cG r) :=
            sumFin_congr (fun r => by by_cases h : r = k <;> simp [h] <;> grind)
          rw [hc, sumFin_update]
          have hm := Rat.mul_pos (a := 1 - x k) (b := cG k) (by grind) hcGk
          grind
        have hlo_ms : heteroMakespan cA cG (prefixAssign N k.val) ≤ heteroMakespan cA cG x + cG k := by
          unfold heteroMakespan rmax; split <;> split <;> grind
        have hhi_A : loadA cA (prefixAssign N (k.val + 1)) ≤ loadA cA x + cA k := by
          rw [hhi_eq]; unfold loadA
          have hc : sumFin (fun r => (if r = k then (1 : Rat) else x r) * cA r) =
              sumFin (fun r => if r = k then cA k else x r * cA r) :=
            sumFin_congr (fun r => by by_cases h : r = k <;> simp [h])
          rw [hc, sumFin_update]
          have hm := Rat.mul_pos hk0 hcAk
          grind
        have hhi_G : loadG cG (prefixAssign N (k.val + 1)) ≤ loadG cG x := by
          rw [hhi_eq]; unfold loadG
          have hc : sumFin (fun r => (1 - (if r = k then (1 : Rat) else x r)) * cG r) =
              sumFin (fun r => if r = k then 0 else (1 - x r) * cG r) :=
            sumFin_congr (fun r => by by_cases h : r = k <;> simp [h] <;> grind)
          rw [hc, sumFin_update]
          have hm := Rat.mul_pos (a := 1 - x k) (b := cG k) (by grind) hcGk
          grind
        have hhi_ms : heteroMakespan cA cG (prefixAssign N (k.val + 1)) ≤ heteroMakespan cA cG x + cA k := by
          unfold heteroMakespan rmax; split <;> split <;> grind
        unfold rmin
        split <;> split <;> grind

theorem thm_g10_hetero_discrete_opposite_mono_and_binpack_ce :
    (∀ {N : Nat} (cA cG : Fin N → Rat) (s : Fin N → Bool) (i j : Fin N),
      i.val < j.val → cA i ≤ cA j → cG j < cG i →
      s i = false → s j = true →
      let s' : Fin N → Bool := fun r => if r = i then true else if r = j then false else s r
      loadA cA (boolToAssign s') ≤ loadA cA (boolToAssign s) ∧
      loadG cG (boolToAssign s') < loadG cG (boolToAssign s) ∧
      heteroMakespan cA cG (boolToAssign s') ≤ heteroMakespan cA cG (boolToAssign s)) ∧
    (let cA : Fin 3 → Rat := fun i => if i.val = 0 then 22 else if i.val = 1 then 29 else 24
     let cG : Fin 3 → Rat := fun i => if i.val = 0 then 35 else if i.val = 1 then 38 else 6
     let sNonPref : Fin 3 → Bool := fun i => decide (i.val = 1)
     (∀ i j : Fin 3, i.val < j.val → cG j / cA j < cG i / cA i) ∧
     heteroMakespan cA cG (boolToAssign sNonPref) = 41 ∧
     (∀ k : Fin 4, 44 ≤ heteroMakespan cA cG (prefixAssign 3 k.val))) := by
  refine ⟨?_, ?_⟩
  · intro N cA cG s i j hij hA hG hsi hsj s'
    have hne : i ≠ j := by intro heq; subst heq; omega
    have hloadA : loadA cA (boolToAssign s') = loadA cA (boolToAssign s) + (cA i - cA j) := by
      unfold loadA
      have hc : sumFin (fun r => boolToAssign s' r * cA r) =
          sumFin (fun r => if r = i then cA i else if r = j then 0 else boolToAssign s r * cA r) :=
        sumFin_congr (fun r => by
          unfold boolToAssign s'
          by_cases h1 : r = i
          · subst h1; simp
          · by_cases h2 : r = j
            · subst h2; simp [h1]
            · simp [h1, h2])
      rw [hc, sumFin_update2 (fun r => boolToAssign s r * cA r) hne]
      have hbi : boolToAssign s i * cA i = 0 := by unfold boolToAssign; simp [hsi]
      have hbj : boolToAssign s j * cA j = cA j := by unfold boolToAssign; simp [hsj]
      rw [hbi, hbj]; grind
    have hloadG : loadG cG (boolToAssign s') = loadG cG (boolToAssign s) + (cG j - cG i) := by
      unfold loadG
      have hc : sumFin (fun r => (1 - boolToAssign s' r) * cG r) =
          sumFin (fun r => if r = i then 0 else if r = j then cG j else (1 - boolToAssign s r) * cG r) :=
        sumFin_congr (fun r => by
          unfold boolToAssign s'
          by_cases h1 : r = i
          · rw [h1]; simp; grind
          · by_cases h2 : r = j
            · rw [h2]; simp [hne.symm]; grind
            · simp [h1, h2])
      rw [hc, sumFin_update2 (fun r => (1 - boolToAssign s r) * cG r) hne]
      have hbi : (1 - boolToAssign s i) * cG i = cG i := by unfold boolToAssign; simp [hsi]; grind
      have hbj : (1 - boolToAssign s j) * cG j = 0 := by unfold boolToAssign; simp [hsj]; grind
      rw [hbi, hbj]; grind
    refine ⟨by grind, by grind, ?_⟩
    unfold heteroMakespan rmax; split <;> split <;> grind
  · dsimp only
    let cA : Fin 3 → Rat := fun i => if i.val = 0 then 22 else if i.val = 1 then 29 else 24
    let cG : Fin 3 → Rat := fun i => if i.val = 0 then 35 else if i.val = 1 then 38 else 6
    let sNonPref : Fin 3 → Bool := fun i => decide (i.val = 1)
    refine ⟨?_, ?_, ?_⟩
    · intro i j hij
      rcases i with ⟨iv, hiv⟩; rcases j with ⟨jv, hjv⟩
      simp only [] at hij
      have hcases : (iv = 0 ∧ jv = 1) ∨ (iv = 0 ∧ jv = 2) ∨ (iv = 1 ∧ jv = 2) := by omega
      rcases hcases with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> (dsimp only [cA, cG]; grind)
    · simp only [heteroMakespan, loadA, loadG, boolToAssign, sumFin, rmax]
      simp; grind
    · intro k
      rcases k with ⟨kv, hkv⟩
      have hcases : kv = 0 ∨ kv = 1 ∨ kv = 2 ∨ kv = 3 := by omega
      rcases hcases with rfl | rfl | rfl | rfl <;>
        (simp only [heteroMakespan, loadA, loadG, prefixAssign, sumFin, rmax]; simp; grind)

/-! ## Group 11 (`fs-7pa9` Notes `L1`–`L3`): Wave-3 `/steal` Theorem-Boundary Closures -/

private def ef4QuadA (d : Nat) : Rat :=
  sumFin (n := 15) (fun idx : Fin 15 =>
    let k : Int := (idx.val : Int) - 7
    let a := ef4CellLo d k
    let b := ef4CellHi d k
    let c : Rat := (k : Rat) / (d : Rat)
    if a < b then c * c * (b - a) else 0)

private def ef4QuadB (d : Nat) : Rat :=
  sumFin (n := 15) (fun idx : Fin 15 =>
    let k : Int := (idx.val : Int) - 7
    let a := ef4CellLo d k
    let b := ef4CellHi d k
    let c : Rat := (k : Rat) / (d : Rat)
    if a < b then c * (b * b - a * a) else 0)

private def ef4QuadC (d : Nat) : Rat :=
  sumFin (n := 15) (fun idx : Fin 15 =>
    let k : Int := (idx.val : Int) - 7
    let a := ef4CellLo d k
    let b := ef4CellHi d k
    if a < b then (b * b * b - a * a * a) / 3 else 0)

private theorem ef4CellMSE_quadratic (γ : Rat) (d : Nat) :
    ef4CellMSE γ d = ef4QuadA d * (γ * γ) - ef4QuadB d * γ + ef4QuadC d := by
  have hA : ef4QuadA d * (γ * γ) =
      sumFin (n := 15) (fun idx : Fin 15 =>
        let k : Int := (idx.val : Int) - 7
        let a := ef4CellLo d k
        let b := ef4CellHi d k
        let c : Rat := (k : Rat) / (d : Rat)
        (γ * γ) * (if a < b then c * c * (b - a) else 0)) := by
    rw [Rat.mul_comm]; unfold ef4QuadA; rw [← sumFin_mul_left]
  have hB : ef4QuadB d * γ =
      sumFin (n := 15) (fun idx : Fin 15 =>
        let k : Int := (idx.val : Int) - 7
        let a := ef4CellLo d k
        let b := ef4CellHi d k
        let c : Rat := (k : Rat) / (d : Rat)
        γ * (if a < b then c * (b * b - a * a) else 0)) := by
    rw [Rat.mul_comm]; unfold ef4QuadB; rw [← sumFin_mul_left]
  rw [hA, hB]
  unfold ef4CellMSE ef4QuadC
  rw [← sumFin_sub, ← sumFin_add]
  apply sumFin_congr
  intro idx
  dsimp only
  split <;> grind

private theorem ef4CrossMoment_eq_half_B (d : Nat) :
    ef4CrossMoment 1 d = ef4QuadB d / 2 := by
  have h : ef4QuadB d / 2 = ((1 : Rat) / 2) * ef4QuadB d := by grind
  rw [h]
  unfold ef4CrossMoment ef4QuadB
  rw [← sumFin_mul_left]
  apply sumFin_congr
  intro idx
  dsimp only
  split <;> grind

private theorem ef4CellLo_of_ge14 {d : Nat} (hd : 14 ≤ d) (idx : Fin 15) :
    ef4CellLo d ((idx.val : Int) - 7) =
      if idx.val = 0 then -((1 : Rat) / 2)
      else (2 * (((idx.val : Int) - 7 : Int) : Rat) - 1) / (2 * (d : Rat)) := by
  have hd_pos : (0 : Rat) < 2 * (d : Rat) := by have := natCast_lt_rat (by omega : 0 < d); grind
  unfold ef4CellLo
  by_cases h0 : idx.val = 0
  · simp [h0]
  · have hne : ((idx.val : Int) - 7) ≠ -7 := by omega
    simp only [h0, hne, ↓reduceIte, rmax]
    have hge_int : -(d : Int) ≤ 2 * ((idx.val : Int) - 7) - 1 := by omega
    have hge_rat : ((-(d : Int) : Int) : Rat) ≤ ((2 * ((idx.val : Int) - 7) - 1 : Int) : Rat) :=
      Rat.intCast_le_intCast.mpr hge_int
    have hle : -((1 : Rat) / 2) ≤ (2 * (((idx.val : Int) - 7 : Int) : Rat) - 1) / (2 * (d : Rat)) := by
      rw [rat_le_div_iff hd_pos]
      have hneg : ((-(d : Int) : Int) : Rat) = -(d : Rat) := by rw [Rat.intCast_neg]; rfl
      have hnum : ((2 * ((idx.val : Int) - 7) - 1 : Int) : Rat) =
          2 * (((idx.val : Int) - 7 : Int) : Rat) - 1 := by simp
      rw [hneg, hnum] at hge_rat
      grind
    have hle' : -((1 : Rat) / 2) ≤ (2 * ((((idx.val : Int) - 7 : Int) : Rat)) - 1) / (2 * (d : Rat)) := hle
    split
    · rfl
    · grind

private theorem ef4CellHi_of_ge14 {d : Nat} (hd : 14 ≤ d) (idx : Fin 15) :
    ef4CellHi d ((idx.val : Int) - 7) =
      if idx.val = 14 then (1 : Rat) / 2
      else (2 * (((idx.val : Int) - 7 : Int) : Rat) + 1) / (2 * (d : Rat)) := by
  have hd_pos : (0 : Rat) < 2 * (d : Rat) := by have := natCast_lt_rat (by omega : 0 < d); grind
  unfold ef4CellHi
  by_cases h14 : idx.val = 14
  · simp [h14]
  · have hlt : idx.val < 14 := by have := idx.isLt; omega
    have hne : ((idx.val : Int) - 7) ≠ 7 := by omega
    simp only [h14, hne, ↓reduceIte, rmin]
    have hlt_int : 2 * ((idx.val : Int) - 7) + 1 < (d : Int) := by omega
    have hlt_rat : ((2 * ((idx.val : Int) - 7) + 1 : Int) : Rat) < ((d : Int) : Rat) :=
      Rat.intCast_lt_intCast.mpr hlt_int
    have hlt_q : (2 * (((idx.val : Int) - 7 : Int) : Rat) + 1) / (2 * (d : Rat)) < (1 : Rat) / 2 := by
      rw [rat_div_lt_iff hd_pos]
      have hnum : ((2 * ((idx.val : Int) - 7) + 1 : Int) : Rat) =
          2 * (((idx.val : Int) - 7 : Int) : Rat) + 1 := by simp
      have hd_cast : ((d : Int) : Rat) = (d : Rat) := rfl
      rw [hnum, hd_cast] at hlt_rat
      grind
    split
    · grind
    · rfl

private theorem ef4Cell_lt_of_ge14 {d : Nat} (hd : 14 ≤ d) (idx : Fin 15) :
    ef4CellLo d ((idx.val : Int) - 7) < ef4CellHi d ((idx.val : Int) - 7) := by
  have hd_pos : (0 : Rat) < 2 * (d : Rat) := by have := natCast_lt_rat (by omega : 0 < d); grind
  rw [ef4CellLo_of_ge14 hd idx, ef4CellHi_of_ge14 hd idx]
  have hlt15 := idx.isLt
  by_cases h0 : idx.val = 0
  · simp only [h0, ↓reduceIte]
    have h14 : ¬ (0 = 14) := by decide
    simp only [h14, ↓reduceIte]
    rw [rat_lt_div_iff hd_pos]
    have h1 : ((-(d : Int) : Int) : Rat) < ((-13 : Int) : Rat) :=
      Rat.intCast_lt_intCast.mpr (by omega)
    have hneg : ((-(d : Int) : Int) : Rat) = -(d : Rat) := by rw [Rat.intCast_neg]; rfl
    rw [hneg] at h1
    have hm13 : ((-13 : Int) : Rat) = -(13 : Rat) := by grind
    rw [hm13] at h1
    have h0sub : ((((0 : Nat) : Int) - 7 : Int) : Rat) = -(7 : Rat) := by grind
    rw [h0sub]
    grind
  · by_cases h14 : idx.val = 14
    · simp only [h14, ↓reduceIte]
      have h14ne0 : ¬ (14 = 0) := by decide
      simp only [h14ne0, ↓reduceIte]
      rw [rat_div_lt_iff hd_pos]
      have h1 : ((13 : Int) : Rat) < ((d : Int) : Rat) :=
        Rat.intCast_lt_intCast.mpr (by omega)
      have hd_cast : ((d : Int) : Rat) = (d : Rat) := rfl
      rw [hd_cast] at h1
      have h14sub : ((((14 : Nat) : Int) - 7 : Int) : Rat) = (7 : Rat) := by grind
      rw [h14sub]
      grind
    · simp only [h0, h14, ↓reduceIte]
      rw [rat_div_lt_div_iff hd_pos hd_pos]
      have hm := Rat.mul_pos (a := (2 : Rat)) (b := 2 * (d : Rat)) (by grind) hd_pos
      grind

private theorem ef4QuadA_eq_clean {d : Nat} (hd : 14 ≤ d) :
    ef4QuadA d = sumFin (n := 15) (fun idx : Fin 15 =>
      let k : Int := (idx.val : Int) - 7
      let a := if idx.val = 0 then -((1 : Rat) / 2) else (2 * (k : Rat) - 1) / (2 * (d : Rat))
      let b := if idx.val = 14 then (1 : Rat) / 2 else (2 * (k : Rat) + 1) / (2 * (d : Rat))
      let c : Rat := (k : Rat) / (d : Rat)
      c * c * (b - a)) := by
  unfold ef4QuadA
  apply sumFin_congr
  intro idx
  dsimp only
  have hlt := ef4Cell_lt_of_ge14 hd idx
  simp only [hlt, ↓reduceIte]
  rw [ef4CellLo_of_ge14 hd idx, ef4CellHi_of_ge14 hd idx]

private theorem ef4QuadB_eq_clean {d : Nat} (hd : 14 ≤ d) :
    ef4QuadB d = sumFin (n := 15) (fun idx : Fin 15 =>
      let k : Int := (idx.val : Int) - 7
      let a := if idx.val = 0 then -((1 : Rat) / 2) else (2 * (k : Rat) - 1) / (2 * (d : Rat))
      let b := if idx.val = 14 then (1 : Rat) / 2 else (2 * (k : Rat) + 1) / (2 * (d : Rat))
      let c : Rat := (k : Rat) / (d : Rat)
      c * (b * b - a * a)) := by
  unfold ef4QuadB
  apply sumFin_congr
  intro idx
  dsimp only
  have hlt := ef4Cell_lt_of_ge14 hd idx
  simp only [hlt, ↓reduceIte]
  rw [ef4CellLo_of_ge14 hd idx, ef4CellHi_of_ge14 hd idx]

private theorem ef4QuadC_eq_clean {d : Nat} (hd : 14 ≤ d) :
    ef4QuadC d = sumFin (n := 15) (fun idx : Fin 15 =>
      let k : Int := (idx.val : Int) - 7
      let a := if idx.val = 0 then -((1 : Rat) / 2) else (2 * (k : Rat) - 1) / (2 * (d : Rat))
      let b := if idx.val = 14 then (1 : Rat) / 2 else (2 * (k : Rat) + 1) / (2 * (d : Rat))
      (b * b * b - a * a * a) / 3) := by
  unfold ef4QuadC
  apply sumFin_congr
  intro idx
  dsimp only
  have hlt := ef4Cell_lt_of_ge14 hd idx
  simp only [hlt, ↓reduceIte]
  rw [ef4CellLo_of_ge14 hd idx, ef4CellHi_of_ge14 hd idx]

private theorem ef4QuadA_14 : ef4QuadA 14 = (33 : Rat) / 392 := by
  rw [ef4QuadA_eq_clean (by decide)]
  simp only [sumFin, Fin.val_zero, Fin.val_succ]
  simp; grind

private theorem ef4QuadB_14 : ef4QuadB 14 = (131 : Rat) / 784 := by
  rw [ef4QuadB_eq_clean (by decide)]
  simp only [sumFin, Fin.val_zero, Fin.val_succ]
  simp; grind

private theorem ef4QuadC_14 : ef4QuadC 14 = (1 : Rat) / 12 := by
  rw [ef4QuadC_eq_clean (by decide)]
  simp only [sumFin, Fin.val_zero, Fin.val_succ]
  simp; grind

private theorem ef4QuadA_15 : ef4QuadA 15 = (56 : Rat) / 675 := by
  rw [ef4QuadA_eq_clean (by decide)]
  simp only [sumFin, Fin.val_zero, Fin.val_succ]
  simp; grind

private theorem ef4QuadB_15 : ef4QuadB 15 = (112 : Rat) / 675 := by
  rw [ef4QuadB_eq_clean (by decide)]
  simp only [sumFin, Fin.val_zero, Fin.val_succ]
  simp; grind

private theorem ef4QuadC_15 : ef4QuadC 15 = (1 : Rat) / 12 := by
  rw [ef4QuadC_eq_clean (by decide)]
  simp only [sumFin, Fin.val_zero, Fin.val_succ]
  simp; grind

theorem thm_g11_l1_ef4_exact_rational_moments_and_dominance :
    ef4CellAlpha 1 14 = (393 : Rat) / 392 ∧
    (1 : Rat) < ef4CellAlpha 1 14 ∧
    ef4CellAlpha 1 15 = (224 : Rat) / 225 ∧
    ef4CellAlpha 1 15 < 1 ∧
    ef4CellMSE 1 15 = (1 : Rat) / 2700 ∧
    ef4CellMSE ((131 : Rat) / 132) 14 = (29 : Rat) / 68992 ∧
    ef4CellMSE 1 14 = (1 : Rat) / 2352 ∧
    ef4CellMSE ((19 : Rat) / 20) 14 = (269 : Rat) / 470400 ∧
    ef4CellMSE 1 15 < ef4CellMSE ((131 : Rat) / 132) 14 ∧
    ef4CellMSE ((131 : Rat) / 132) 14 < ef4CellMSE 1 14 ∧
    ef4CellMSE 1 14 < ef4CellMSE ((19 : Rat) / 20) 14 ∧
    (∀ γ : Rat, ef4CellMSE ((131 : Rat) / 132) 14 ≤ ef4CellMSE γ 14) ∧
    (∀ γ : Rat, ef4CellMSE 1 15 ≤ ef4CellMSE γ 15) := by
  have ha14 : ef4CellAlpha 1 14 = (393 : Rat) / 392 := by
    unfold ef4CellAlpha; rw [ef4CrossMoment_eq_half_B, ef4QuadB_14]; grind
  have ha15 : ef4CellAlpha 1 15 = (224 : Rat) / 225 := by
    unfold ef4CellAlpha; rw [ef4CrossMoment_eq_half_B, ef4QuadB_15]; grind
  have hq14 : ∀ γ : Rat, ef4CellMSE γ 14 =
      ((33 : Rat) / 392) * ((γ - (131 : Rat) / 132) * (γ - (131 : Rat) / 132)) + (29 : Rat) / 68992 := by
    intro γ; rw [ef4CellMSE_quadratic, ef4QuadA_14, ef4QuadB_14, ef4QuadC_14]; grind
  have hq15 : ∀ γ : Rat, ef4CellMSE γ 15 =
      ((56 : Rat) / 675) * ((γ - 1) * (γ - 1)) + (1 : Rat) / 2700 := by
    intro γ; rw [ef4CellMSE_quadratic, ef4QuadA_15, ef4QuadB_15, ef4QuadC_15]; grind
  have hm15 : ef4CellMSE 1 15 = (1 : Rat) / 2700 := by rw [hq15]; grind
  have hm14_opt : ef4CellMSE ((131 : Rat) / 132) 14 = (29 : Rat) / 68992 := by rw [hq14]; grind
  have hm14_1 : ef4CellMSE 1 14 = (1 : Rat) / 2352 := by rw [hq14]; grind
  have hm14_95 : ef4CellMSE ((19 : Rat) / 20) 14 = (269 : Rat) / 470400 := by rw [hq14]; grind
  refine ⟨ha14, by rw [ha14]; grind, ha15, by rw [ha15]; grind,
    hm15, hm14_opt, hm14_1, hm14_95,
    by rw [hm15, hm14_opt]; grind,
    by rw [hm14_opt, hm14_1]; grind,
    by rw [hm14_1, hm14_95]; grind, ?_, ?_⟩
  · intro γ
    rw [hm14_opt, hq14 γ]
    have hsq := sq_nonneg (γ - (131 : Rat) / 132)
    have hm := Rat.mul_nonneg (a := (33 : Rat) / 392) (by grind) hsq
    grind
  · intro γ
    rw [hm15, hq15 γ]
    have hsq := sq_nonneg (γ - 1)
    have hm := Rat.mul_nonneg (a := (56 : Rat) / 675) (by grind) hsq
    grind

private theorem stickyRollbackN_poisoned {Q : Type} : ∀ k : Nat,
    stickyRollbackN k (.poisoned : StickyState Q) = .poisoned
  | 0 => rfl
  | k + 1 => stickyRollbackN_poisoned k

private theorem stickyRollbackN_add {Q : Type} : ∀ (a b : Nat) (st : StickyState Q),
    stickyRollbackN (a + b) st = stickyRollbackN b (stickyRollbackN a st)
  | 0, _, _ => by simp [stickyRollbackN]
  | a + 1, b, st => by
      rw [Nat.succ_add]
      exact stickyRollbackN_add a b (stickyRollback st)

private theorem runSafeTryList_rollback {Q Tok : Type} (G : GrammarAutomaton Q Tok) :
    ∀ (ts : List Tok) (q : Q) (undo : List Q),
      let res := runSafeTryList G (.ok q undo) ts
      stickyRollbackN res.1 res.2 = .ok q undo
  | [], _, _ => rfl
  | t :: ts, q, undo => by
      dsimp only [runSafeTryList, safeTryConsume]
      by_cases hacc : G.accept q t = true
      · simp only [hacc, ↓reduceIte]
        have ih := runSafeTryList_rollback G ts (G.step q t) (q :: undo)
        dsimp only at ih
        have h1 : 1 + (runSafeTryList G (.ok (G.step q t) (q :: undo)) ts).1 =
            (runSafeTryList G (.ok (G.step q t) (q :: undo)) ts).1 + 1 := Nat.add_comm _ _
        rw [h1, stickyRollbackN_add, ih]
        rfl
      · simp only [hacc, ↓reduceIte, Bool.false_eq_true, Nat.zero_add]
        exact runSafeTryList_rollback G ts q undo

theorem thm_g11_l2_llguidance_sticky_error_monad_reversibility :
    (∀ {Q Tok : Type} (G : GrammarAutomaton Q Tok) (q : Q) (undo : List Q) (t : Tok) (k : Nat),
      G.accept q t = false →
      unsafeConsume G (.ok q undo) t = .poisoned ∧
      stickyRollbackN k (unsafeConsume G (.ok q undo) t) = .poisoned ∧
      stickyRollbackN k (unsafeConsume G (.ok q undo) t) ≠ .ok q undo) ∧
    (∀ {Q Tok : Type} (G : GrammarAutomaton Q Tok) (q : Q) (undo : List Q) (ts : List Tok),
      let res := runSafeTryList G (.ok q undo) ts
      stickyRollbackN res.1 res.2 = .ok q undo) := by
  refine ⟨?_, ?_⟩
  · intro Q Tok G q undo t k hrej
    have hu : unsafeConsume G (.ok q undo) t = .poisoned := by
      unfold unsafeConsume; simp [hrej]
    have hr : stickyRollbackN k (unsafeConsume G (.ok q undo) t) = .poisoned := by
      rw [hu]; exact stickyRollbackN_poisoned k
    refine ⟨hu, hr, ?_⟩
    rw [hr]
    intro hcontra
    cases hcontra
  · intro Q Tok G q undo ts
    exact runSafeTryList_rollback G ts q undo

theorem thm_g11_l3_two_way_block_ldlq_zero_regret_dominance :
    (∀ h0 h1 c v0 v1 : Rat,
      0 < h0 → 0 < h1 →
      blockLdlqJFwd h0 h1 c v0 v1 - blockLdlqJBwd h0 h1 c v0 v1 =
        ((c * c) / (h0 * h1)) * (v1 * h1 - v0 * h0) ∧
      blockLdlqJTwoWay h0 h1 c v0 v1 ≤ blockLdlqJFwd h0 h1 c v0 v1 ∧
      blockLdlqJTwoWay h0 h1 c v0 v1 ≤ blockLdlqJBwd h0 h1 c v0 v1 ∧
      (c ≠ 0 → v0 * h0 < v1 * h1 →
        blockLdlqJTwoWay h0 h1 c v0 v1 < blockLdlqJFwd h0 h1 c v0 v1) ∧
      (c ≠ 0 → v1 * h1 < v0 * h0 →
        blockLdlqJTwoWay h0 h1 c v0 v1 < blockLdlqJBwd h0 h1 c v0 v1)) ∧
    (blockLdlqJTwoWay 4 1 1 4 1 < blockLdlqJBwd 4 1 1 4 1 ∧
     blockLdlqJTwoWay 1 4 1 1 4 < blockLdlqJFwd 1 4 1 1 4) := by
  refine ⟨?_, ?_⟩
  · intro h0 h1 c v0 v1 hh0 hh1
    have hprod : 0 < h0 * h1 := Rat.mul_pos hh0 hh1
    have hdiff : blockLdlqJFwd h0 h1 c v0 v1 - blockLdlqJBwd h0 h1 c v0 v1 =
        ((c * c) / (h0 * h1)) * (v1 * h1 - v0 * h0) := by
      unfold blockLdlqJFwd blockLdlqJBwd
      have heq1 : (c * c) / h1 = ((c * c) / (h0 * h1)) * h0 := by
        rw [rat_div_eq_iff (by grind : h1 ≠ 0)]
        have hcan := rat_div_mul_cancel (a := h0 * h1) (b := c * c) (by grind)
        calc c * c = ((c * c) / (h0 * h1)) * (h0 * h1) := hcan.symm
          _ = ((c * c) / (h0 * h1)) * h0 * h1 := by grind
      have heq2 : (c * c) / h0 = ((c * c) / (h0 * h1)) * h1 := by
        rw [rat_div_eq_iff (by grind : h0 ≠ 0)]
        have hcan := rat_div_mul_cancel (a := h0 * h1) (b := c * c) (by grind)
        calc c * c = ((c * c) / (h0 * h1)) * (h0 * h1) := hcan.symm
          _ = ((c * c) / (h0 * h1)) * h1 * h0 := by grind
      rw [heq1, heq2]
      grind
    refine ⟨hdiff, ?_, ?_, ?_, ?_⟩
    · unfold blockLdlqJTwoWay rmin; split <;> grind
    · unfold blockLdlqJTwoWay rmin; split <;> grind
    · intro hc hlt
      have hc2 : 0 < c * c := sq_pos_of_ne_zero hc
      have hfac : 0 < (c * c) / (h0 * h1) := rat_div_pos hc2 hprod
      have hpos := Rat.mul_pos hfac (b := v1 * h1 - v0 * h0) (by grind)
      unfold blockLdlqJTwoWay rmin; split <;> grind
    · intro hc hlt
      have hc2 : 0 < c * c := sq_pos_of_ne_zero hc
      have hfac : 0 < (c * c) / (h0 * h1) := rat_div_pos hc2 hprod
      have hneg := Rat.mul_pos hfac (b := v0 * h0 - v1 * h1) (by grind)
      unfold blockLdlqJTwoWay rmin; split <;> grind
  · unfold blockLdlqJTwoWay blockLdlqJFwd blockLdlqJBwd rmin
    constructor <;> split <;> grind

/-! ## Kernel-Checked Non-Vacuity Smoke Witnesses for Parameterized `∀` Conjuncts -/

private theorem nonvacuity_witnesses_all_groups :
    (dot (fun _ : Fin 1 => (1 : Rat)) (fun _ => 1) < 3) ∧
    (0 < varB1Shear 10 20 8 1 (1 / 2)) ∧
    (countTrue (topKMask (fun u : Fin 2 => u) 1) = 1) ∧
    (0 < (runGdnAbsorbed 1 (fun _ _ : Fin 1 => 0) []).1) ∧
    (denseRooflinePower 1 1 1 1 1 = 1 / 2) ∧
    (8 ≤ distSqInt (e8cwVec (fun _ => false) (fun _ => false))
      (e8cwVec (fun i : Fin 8 => decide (i.val < 2)) (fun _ => false))) ∧
    (gdnSteadyVar 1 0 4 = 256 * gdnSteadyVar 1 0 8) ∧
    (orderStat (fun i : Fin 4 => (i.val : Rat)) 1 ≤
      orderStat (fun i : Fin 4 => if i.val = 0 then -10 else (i.val : Rat)) 2) ∧
    (wlsSlope (fun _ : Fin 2 => (1 : Rat)) (fun i => (i.val : Rat)) (fun i => 2 * (i.val : Rat) + 3) = 2) ∧
    (bopfBand 0 3 60 60 = 0 ∧ bopfBand 3 3 0 60 = 0 ∧ bopfBand 2 3 59 60 = 1) ∧
    (blockLdlqJTwoWay 4 1 1 4 1 ≤ blockLdlqJFwd 4 1 1 4 1) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact thm_g1_prefix_code_soundness_and_bhi_wall.1 (fun _ => 1) (fun _ => 1) (fun _ => 1) 1 0 0 3
      (by grind) (by grind) (by grind) (by simp [normSq, dot, sumFin]; grind) (by simp [normSq, dot, sumFin]; grind)
      (by simp [dot, sumFin]; grind)
  · exact (thm_g2_varb1_repaired_column_shear_and_naive_ce.1 10 20 8 1 (1 / 2)
      (by grind) (by grind) (by grind) (by grind) (by grind) (by grind)).2
  · exact (thm_g3_top_k_superlevel_closure_and_greedy_opt.2 (N := 2) (K := 1)
      (fun u => if u.val = 0 then none else some ⟨0, by decide⟩)
      (fun u => if u.val = 0 then 1 else 0) (fun i => i) (fun u => u)
      (fun _ => rfl) (fun _ => rfl)
      (fun i j hij => by rcases i with ⟨iv, _⟩; rcases j with ⟨jv, _⟩; simp at hij; split <;> split <;> grind)
      (fun u p hp => by
        rcases u with ⟨uv, huv⟩; rcases p with ⟨pv, hpv⟩
        by_cases h0 : uv = 0
        · simp [h0] at hp
        · simp [h0] at hp; subst hp; simp; omega)
      (by decide)).2.1
  · exact (thm_g4_log_scale_isometry_and_pow2_renorm.1 (d := 1) 1 (fun _ _ => 0) [] (by grind)
      (fun _ h => by simp at h)).1
  · have h := (thm_g5_roofline_c_bw_knee_separation_and_identifiability.1 1 1 1 1 1
      (by grind) (by grind) (by grind) (by grind) (by grind)).2.mpr (by grind)
    grind
  · exact thm_g6_free_true_e8_coset_parity_doubles_dmin_sq.2.1 _ _ _ _
      (by decide) (by decide) ⟨⟨0, by decide⟩, Or.inl (by decide)⟩
  · exact thm_g7_gdn_fovea_fast_head_floor_and_256x_penalty.2.2 1 0 (by grind) (by grind) (by grind)
  · exact thm_g8_global_quantile_localized_burst_blindness.2.1
      (fun i : Fin 4 => (i.val : Rat))
      (fun i : Fin 4 => if i.val = 0 then -10 else (i.val : Rat))
      (fun i : Fin 4 => decide (i.val = 0)) 2 (by decide) (by decide)
      (fun i hi => by simp at hi; simp [hi])
  · exact (thm_g9_potas_exceedance_affine_equivariance.2.2.2
      (fun _ : Fin 2 => (1 : Rat)) (fun i => (i.val : Rat)) 2 3
      (by simp [sumFin]; grind)
      (wlsVar_pos_of_two_ne _ _ ⟨0, by decide⟩ ⟨1, by decide⟩ (fun _ => by grind) (by grind))).1
  · have hwait := thm_g10_hyperbolic_aging_bopf_starvation_freedom.2.2.2.2 0 3 2 60 59 60
      (Or.inr ⟨by grind, by grind⟩) (by omega) (by grind)
    have hjump := thm_g10_hyperbolic_aging_bopf_starvation_freedom.2.2.2.2 3 3 2 0 59 60
      (Or.inl ⟨by omega, by omega⟩) (by omega) (by grind)
    exact ⟨hwait.1, hjump.1, hwait.2.1⟩
  · exact (thm_g11_l3_two_way_block_ldlq_zero_regret_dominance.1 4 1 1 4 1 (by grind) (by grind)).2.1
