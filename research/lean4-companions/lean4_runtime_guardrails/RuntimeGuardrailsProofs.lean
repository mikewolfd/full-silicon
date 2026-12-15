import RuntimeGuardrailsDefs

/-!
# RuntimeGuardrailsProofs
100% Pure-`Init` machine-checked proofs for all 32 frozen theorem declarations in
`RuntimeGuardrailsSpec.lean` covering all 6 restored `/frontier-ml-architect` guardrail laws
(`U1.1`, `U2.4`, `U3.3`, `U4.3` + rescued `U4.2(2)` + `I1`, `U5.4`, `U6.1`) and all
explicit negative controls.

ZERO Mathlib, ZERO `sorry`, ZERO custom `axiom`, ZERO `native_decide`.
-/

open ExactPrelude

/-! ## Private Pure-`Init` Algebra, Finite-Sum & Order Helpers -/

private theorem rabs_add_le (x y : Rat) : rabs (x + y) ≤ rabs x + rabs y := by
  unfold rabs; split <;> split <;> split <;> grind

private theorem rabs_mul (x y : Rat) : rabs (x * y) = rabs x * rabs y := by
  unfold rabs
  by_cases hx : 0 ≤ x <;> by_cases hy : 0 ≤ y
  · have hxy : 0 ≤ x * y := Rat.mul_nonneg hx hy
    simp [hx, hy, hxy]
  · have hny : 0 ≤ -y := by grind
    have hxy' : 0 ≤ x * (-y) := Rat.mul_nonneg hx hny
    by_cases hz : 0 ≤ x * y <;> (simp [hx, hy, hz]; grind)
  · have hnx : 0 ≤ -x := by grind
    have hxy' : 0 ≤ (-x) * y := Rat.mul_nonneg hnx hy
    by_cases hz : 0 ≤ x * y <;> (simp [hx, hy, hz]; grind)
  · have hnx : 0 ≤ -x := by grind
    have hny : 0 ≤ -y := by grind
    have hxy' : 0 ≤ (-x) * (-y) := Rat.mul_nonneg hnx hny
    have hxy : 0 ≤ x * y := by grind
    simp [hx, hy, hxy]; grind

private theorem rat_div_mul_cancel {a b : Rat} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [Rat.mul_comm]; exact rat_mul_div_cancel hb

private theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact Rat.mul_pos ha (Rat.inv_pos.mpr hb)

private theorem rat_div_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  rw [Rat.div_def]
  exact Rat.mul_nonneg ha (by have := Rat.inv_pos.mpr hb; grind)

private theorem rat_div_lt_div_of_lt {a b c : Rat} (hc : 0 < c) (hab : a < b) :
    a / c < b / c := by
  have hdiff : 0 < (b - a) / c := rat_div_pos (by grind) hc
  have hsub : b / c - a / c = (b - a) / c := by
    rw [Rat.div_def, Rat.div_def, Rat.div_def]; grind
  grind

private theorem rat_div_le_div_of_le {a b c : Rat} (hc : 0 < c) (hab : a ≤ b) :
    a / c ≤ b / c := by
  have hdiff : 0 ≤ (b - a) / c := rat_div_nonneg (by grind) hc
  have hsub : b / c - a / c = (b - a) / c := by
    rw [Rat.div_def, Rat.div_def, Rat.div_def]; grind
  grind

private theorem rat_lt_div_iff {a b c : Rat} (hc : 0 < c) : a < b / c ↔ a * c < b := by
  have hcne : c ≠ 0 := by grind
  constructor
  · intro h
    have hmul : 0 < (b / c - a) * c := Rat.mul_pos (by grind) hc
    have hcancel : (b / c) * c = b := rat_div_mul_cancel hcne
    grind
  · intro h
    have hdiv := rat_div_lt_div_of_lt hc h
    have hcancel : (a * c) / c = a := by
      rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel c hcne, Rat.mul_one]
    grind

private theorem rat_div_lt_iff {a b c : Rat} (hc : 0 < c) : a / c < b ↔ a < b * c := by
  have hcne : c ≠ 0 := by grind
  constructor
  · intro h
    have hmul : 0 < (b - a / c) * c := Rat.mul_pos (by grind) hc
    have hcancel : (a / c) * c = a := rat_div_mul_cancel hcne
    grind
  · intro h
    have hdiv := rat_div_lt_div_of_lt hc h
    have hcancel : (b * c) / c = b := by
      rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel c hcne, Rat.mul_one]
    grind

private theorem rat_le_div_iff {a b c : Rat} (hc : 0 < c) : a ≤ b / c ↔ a * c ≤ b := by
  have hcne : c ≠ 0 := by grind
  constructor
  · intro h
    have hmul : 0 ≤ (b / c - a) * c := Rat.mul_nonneg (by grind) (by grind)
    have hcancel : (b / c) * c = b := rat_div_mul_cancel hcne
    grind
  · intro h
    have hdiv := rat_div_le_div_of_le hc h
    have hcancel : (a * c) / c = a := by
      rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel c hcne, Rat.mul_one]
    grind

private theorem rat_div_le_iff {a b c : Rat} (hc : 0 < c) : a / c ≤ b ↔ a ≤ b * c := by
  have hcne : c ≠ 0 := by grind
  constructor
  · intro h
    have hmul : 0 ≤ (b - a / c) * c := Rat.mul_nonneg (by grind) (by grind)
    have hcancel : (a / c) * c = a := rat_div_mul_cancel hcne
    grind
  · intro h
    have hdiv := rat_div_le_div_of_le hc h
    have hcancel : (b * c) / c = b := by
      rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel c hcne, Rat.mul_one]
    grind

private theorem rat_div_eq_iff {a b c : Rat} (hc : c ≠ 0) : a / c = b ↔ a = b * c := by
  constructor
  · intro h
    have hmul := congrArg (fun z => z * c) h
    rw [rat_div_mul_cancel hc] at hmul
    exact hmul
  · intro h
    rw [h, Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel c hc, Rat.mul_one]

private theorem rat_div_add_div_same (a b c : Rat) : a / c + b / c = (a + b) / c := by
  rw [Rat.div_def, Rat.div_def, Rat.div_def]; grind

private theorem rat_div_sub_div_same (a b c : Rat) : a / c - b / c = (a - b) / c := by
  rw [Rat.div_def, Rat.div_def, Rat.div_def]; grind

private theorem rat_mul_div_assoc (a b c : Rat) : a * (b / c) = (a * b) / c := by
  rw [Rat.div_def, Rat.div_def, Rat.mul_assoc]

private theorem rat_div_mul_assoc (a b c : Rat) : (a / b) * c = (a * c) / b := by
  rw [Rat.div_def, Rat.div_def]; grind

private theorem rat_div_lt_div_iff {a b c d : Rat} (hb : 0 < b) (hd : 0 < d) :
    a / b < c / d ↔ a * d < c * b := by
  rw [rat_div_lt_iff hb, rat_div_mul_assoc, rat_lt_div_iff hd]

private theorem rat_div_le_div_iff {a b c d : Rat} (hb : 0 < b) (hd : 0 < d) :
    a / b ≤ c / d ↔ a * d ≤ c * b := by
  rw [rat_div_le_iff hb, rat_div_mul_assoc, rat_le_div_iff hd]

private theorem natCast_pos {n : Nat} (hn : 0 < n) : (0 : Rat) < (n : Rat) := by
  have h := Rat.natCast_lt_natCast.mpr hn
  grind

private theorem natCast_ge {a b : Nat} (h : a ≤ b) : (a : Rat) ≤ (b : Rat) :=
  Rat.natCast_le_natCast.mpr h

private theorem rpow_ne_zero {y : Rat} (hy : y ≠ 0) : ∀ n : Nat, rpow y n ≠ 0
  | 0 => by simp [rpow]
  | n + 1 => by
      simp only [rpow]
      intro h
      have h1 := congrArg (fun z => y⁻¹ * z) h
      simp only [← Rat.mul_assoc, Rat.inv_mul_cancel y hy, Rat.one_mul, Rat.mul_zero] at h1
      exact rpow_ne_zero hy n h1

private theorem rpow_one_eq_one : ∀ n : Nat, rpow (1 : Rat) n = 1
  | 0 => rfl
  | n + 1 => by simp [rpow, rpow_one_eq_one n]

private theorem rabs_div_pos {x y : Rat} (hy : 0 < y) : rabs (x / y) = rabs x / y := by
  have hyne : y ≠ 0 := by grind
  have hmul : rabs (x / y) * rabs y = rabs ((x / y) * y) := (rabs_mul (x / y) y).symm
  rw [rat_div_mul_cancel hyne] at hmul
  have hry : rabs y = y := by unfold rabs; split <;> grind
  rw [hry] at hmul
  exact ((rat_div_eq_iff hyne).mpr hmul.symm).symm

private theorem rabs_eq_one_of_sq_eq_one {x : Rat} (hx : x * x = 1) : rabs x = 1 := by
  unfold rabs
  by_cases h0 : 0 ≤ x
  · have h2 : (x - 1) * (x + 1) = 0 := by grind
    have hne : x + 1 ≠ 0 := by grind
    have hm := congrArg (fun z => z * (x + 1)⁻¹) h2
    simp only [Rat.mul_assoc, Rat.mul_inv_cancel (x + 1) hne, Rat.mul_one, Rat.zero_mul] at hm
    simp [h0]; grind
  · have h2 : (-x - 1) * (-x + 1) = 0 := by grind
    have hne : -x + 1 ≠ 0 := by grind
    have hm := congrArg (fun z => z * (-x + 1)⁻¹) h2
    simp only [Rat.mul_assoc, Rat.mul_inv_cancel (-x + 1) hne, Rat.mul_one, Rat.zero_mul] at hm
    simp [h0]; grind

private theorem rpow_two_eq_natCast : ∀ n : Nat, ((2 ^ n : Nat) : Rat) = rpow 2 n
  | 0 => by simp [rpow]
  | n + 1 => by
      have ih := rpow_two_eq_natCast n
      have hpow : 2 ^ (n + 1) = 2 * 2 ^ n := by rw [Nat.pow_succ, Nat.mul_comm]
      rw [hpow, Rat.natCast_mul, ih, rpow]
      grind

private theorem rpow_div {x y : Rat} (hy : y ≠ 0) :
    ∀ n : Nat, rpow (x / y) n = rpow x n / rpow y n
  | 0 => by simp [rpow]; grind
  | n + 1 => by
      simp only [rpow, rpow_div hy n]
      have hyn : rpow y n ≠ 0 := rpow_ne_zero hy n
      have hyn' : y * rpow y n ≠ 0 := rpow_ne_zero hy (n + 1)
      symm
      apply (rat_div_eq_iff hyn').mpr
      calc x * rpow x n
          = ((x / y) * y) * ((rpow x n / rpow y n) * rpow y n) := by
              rw [rat_div_mul_cancel hy, rat_div_mul_cancel hyn]
        _ = (x / y) * (rpow x n / rpow y n) * (y * rpow y n) := by grind

private theorem rpow_ge_one_add_mul {c : Rat} (hc : 0 ≤ c) :
    ∀ t : Nat, 1 + (t : Rat) * c ≤ rpow (1 + c) t
  | 0 => by simp [rpow]; grind
  | t + 1 => by
      have ih := rpow_ge_one_add_mul hc t
      have h1c : 0 ≤ 1 + c := by grind
      have hmul : (1 + c) * (1 + (t : Rat) * c) ≤ (1 + c) * rpow (1 + c) t := by
        have hdiff : 0 ≤ (1 + c) * (rpow (1 + c) t - (1 + (t : Rat) * c)) :=
          Rat.mul_nonneg h1c (by grind)
        grind
      have htc2 : 0 ≤ (t : Rat) * (c * c) :=
        Rat.mul_nonneg (Rat.natCast_nonneg (a := t)) (sq_nonneg c)
      change 1 + ((t + 1 : Nat) : Rat) * c ≤ (1 + c) * rpow (1 + c) t
      have hcast : ((t + 1 : Nat) : Rat) = (t : Rat) + 1 := by simp [Rat.natCast_add]
      rw [hcast]
      grind

private theorem rat_archimedean_nat (x : Rat) : ∃ n : Nat, x < (n : Rat) := by
  by_cases hx : 0 ≤ x
  · let n : Nat := (x.floor + 1).toNat
    refine ⟨n, ?_⟩
    have hfl : x < ((x.floor + 1 : Int) : Rat) := Rat.lt_floor_add_one x
    have hpos : (0 : Rat) < ((x.floor + 1 : Int) : Rat) := by grind
    have hnn : 0 ≤ x.floor + 1 := by
      have hlti := Rat.intCast_lt_intCast.mp hpos; omega
    have hcast : (n : Rat) = ((x.floor + 1 : Int) : Rat) := by
      unfold n
      rw [← Rat.intCast_natCast, Int.toNat_of_nonneg hnn]
    rw [hcast]; exact hfl
  · exact ⟨0, by grind⟩

private theorem rat_archimedean_rpow_lt {r ε : Rat}
    (hr0 : 0 < r) (hr1 : r < 1) (hε : 0 < ε) :
    ∃ t : Nat, rpow r t < ε := by
  let invR : Rat := (1 : Rat) / r
  have hinv_gt : 1 < invR := (rat_lt_div_iff hr0).mpr (by grind)
  let c : Rat := invR - 1
  have hc : 0 < c := by grind
  obtain ⟨t, hbt⟩ := rat_archimedean_nat ((1 : Rat) / (c * ε))
  refine ⟨t, ?_⟩
  have h1_lt : 1 < (t : Rat) * (c * ε) := by
    have h1 := (rat_div_lt_iff (Rat.mul_pos hc hε)).mp hbt
    grind
  have hbern : 1 + (t : Rat) * c ≤ rpow (1 + c) t := rpow_ge_one_add_mul (by grind) t
  have h1c_eq : 1 + c = invR := by unfold c; grind
  rw [h1c_eq] at hbern
  have hinv_pos : 0 < invR := by grind
  have hrt_prod : rpow r t * rpow invR t = 1 := by
    rw [← rpow_mul_distrib]
    have hprod : r * invR = 1 := by unfold invR; exact rat_mul_div_cancel (by grind)
    rw [hprod]
    exact rpow_one_eq_one t
  have hinvt_pos : 0 < rpow invR t := rpow_pos hinv_pos t
  have hstep : 1 < rpow invR t * ε := by
    have h1 : (1 + (t : Rat) * c) * ε ≤ rpow invR t * ε := by
      have hd : 0 ≤ (rpow invR t - (1 + (t : Rat) * c)) * ε :=
        Rat.mul_nonneg (by grind) (by grind)
      grind
    grind
  have hrt_eq : rpow r t = 1 / rpow invR t := by
    symm
    apply (rat_div_eq_iff (by grind)).mpr
    grind
  rw [hrt_eq]
  exact (rat_div_lt_iff hinvt_pos).mpr (by grind)

private theorem sumFin_const : {n : Nat} → (c : Rat) →
    sumFin (fun (_ : Fin n) => c) = (n : Rat) * c
  | 0, _ => by simp [sumFin]
  | n + 1, c => by
      simp only [sumFin, sumFin_const (n := n) c]
      have hcast : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by simp [Rat.natCast_add]
      rw [hcast]; grind

private theorem sumFin_mul_right {n : Nat} (f : Fin n → Rat) (c : Rat) :
    sumFin (fun i => f i * c) = sumFin f * c := by
  have h : sumFin (fun i => f i * c) = sumFin (fun i => c * f i) :=
    sumFin_congr (fun i => by grind)
  rw [h, sumFin_mul_left]; grind

private theorem sumFin_div_right {n : Nat} (f : Fin n → Rat) (c : Rat) :
    sumFin (fun i => f i / c) = sumFin f / c := by
  simp only [Rat.div_def]
  exact sumFin_mul_right f c⁻¹

private theorem sumFin_swap : {m n : Nat} → (f : Fin m → Fin n → Rat) →
    sumFin (fun i => sumFin (fun j => f i j)) = sumFin (fun j => sumFin (fun i => f i j))
  | 0, n, _ => by
      simp only [sumFin]
      symm
      exact sumFin_const_zero (n := n)
  | m + 1, n, f => by
      simp only [sumFin, sumFin_swap (m := m) (n := n) (fun i j => f i.succ j)]
      rw [← sumFin_add]

private theorem sumFin_single : {n : Nat} → (k : Fin n) → (c : Rat) →
    sumFin (fun i : Fin n => if i = k then c else 0) = c
  | 0, k, _ => Fin.elim0 k
  | n + 1, k, c => by
      cases k using Fin.cases with
      | zero =>
          simp only [sumFin, ↓reduceIte]
          have hrest : sumFin (fun i : Fin n => if i.succ = (0 : Fin (n + 1)) then c else 0) = 0 := by
            rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun i => by simp [Fin.succ_ne_zero])]
            exact sumFin_const_zero
          rw [hrest]; grind
      | succ k' =>
          simp only [sumFin]
          have h0 : ¬ ((0 : Fin (n + 1)) = k'.succ) := (Fin.succ_ne_zero k').symm
          simp only [h0, ↓reduceIte]
          have hrest : sumFin (fun i : Fin n => if i.succ = k'.succ then c else 0) =
              sumFin (fun i : Fin n => if i = k' then c else 0) :=
            sumFin_congr (fun i => by simp [Fin.succ_inj])
          rw [hrest, sumFin_single k' c]; grind

private theorem sumFin_perm {n : Nat} (f : Fin n → Rat)
    (π π_inv : Fin n → Fin n)
    (h_left : ∀ j, π_inv (π j) = j) (h_right : ∀ j, π (π_inv j) = j) :
    sumFin (fun j => f (π j)) = sumFin f := by
  have h1 : sumFin (fun j => f (π j)) =
      sumFin (fun j => sumFin (fun k => if π j = k then f k else 0)) := by
    apply sumFin_congr
    intro j
    have hs := sumFin_single (π j) (f (π j))
    have hcongr : sumFin (fun k => if π j = k then f k else 0) =
        sumFin (fun k => if k = π j then f (π j) else 0) := by
      apply sumFin_congr
      intro k
      by_cases hk : k = π j
      · subst hk; simp
      · have hk' : π j ≠ k := fun h => hk h.symm
        simp [hk, hk']
    rw [hcongr, hs]
  rw [h1, sumFin_swap]
  apply sumFin_congr
  intro k
  have heq : sumFin (fun j => if π j = k then f k else 0) =
      sumFin (fun j => if j = π_inv k then f k else 0) := by
    apply sumFin_congr
    intro j
    have hiff : π j = k ↔ j = π_inv k := by
      constructor
      · intro h; rw [← h, h_left]
      · intro h; rw [h, h_right]
    by_cases hj : j = π_inv k
    · have h1 : π j = k := hiff.mpr hj
      calc (if π j = k then f k else 0) = f k := by simp [h1]
        _ = (if j = π_inv k then f k else 0) := by simp [hj]
    · have hne : π j ≠ k := fun h => hj (hiff.mp h)
      calc (if π j = k then f k else 0) = 0 := by simp [hne]
        _ = (if j = π_inv k then f k else 0) := by simp [hj]
  rw [heq, sumFin_single]

private theorem sumFin_lt_sumFin : {n : Nat} → {f g : Fin (n + 1) → Rat} →
    (∀ i, f i < g i) → sumFin f < sumFin g
  | 0, f, g, h => by
      change f 0 + 0 < g 0 + 0
      have h0 := h 0
      grind
  | n + 1, f, g, h => by
      change f 0 + sumFin (fun i => f i.succ) < g 0 + sumFin (fun i => g i.succ)
      have h0 := h 0
      have hr := sumFin_lt_sumFin (n := n) (fun i => h i.succ)
      grind

private theorem sumFin_pos_of_pos {n : Nat} {f : Fin (n + 1) → Rat}
    (hf : ∀ i, 0 < f i) : 0 < sumFin f := by
  have hlt := sumFin_lt_sumFin (f := fun _ => (0 : Rat)) (g := f) hf
  rw [sumFin_const_zero] at hlt
  exact hlt

private theorem sumFin_term_le : {n : Nat} → {f : Fin n → Rat} →
    (∀ i, 0 ≤ f i) → ∀ j : Fin n, f j ≤ sumFin f
  | 0, _, _, j => Fin.elim0 j
  | n + 1, f, hf, j => by
      cases j using Fin.cases with
      | zero =>
          simp only [sumFin]
          have hr := sumFin_nonneg (fun k => hf k.succ)
          grind
      | succ k =>
          simp only [sumFin]
          have h0 := hf 0
          have hr := sumFin_term_le (n := n) (fun r => hf r.succ) k
          grind

private theorem sumFinInt_const_zero : {n : Nat} →
    sumFinInt (fun (_ : Fin n) => (0 : Int)) = 0
  | 0 => rfl
  | n + 1 => by simp [sumFinInt, sumFinInt_const_zero (n := n)]

private theorem sumFinInt_congr : {n : Nat} → {f g : Fin n → Int} →
    (∀ i, f i = g i) → sumFinInt f = sumFinInt g
  | 0, _, _, _ => rfl
  | n + 1, f, g, h => by
      simp only [sumFinInt, h 0, sumFinInt_congr (n := n) (fun i => h i.succ)]

private theorem sumFinInt_mul_left : {n : Nat} → (c : Int) → (f : Fin n → Int) →
    sumFinInt (fun i => c * f i) = c * sumFinInt f
  | 0, _, _ => by simp [sumFinInt]
  | n + 1, c, f => by
      simp only [sumFinInt, sumFinInt_mul_left (n := n)]
      grind

private theorem sumFinInt_single : {n : Nat} → (k : Fin n) → (c : Int) →
    sumFinInt (fun i : Fin n => if i = k then c else 0) = c
  | 0, k, _ => Fin.elim0 k
  | n + 1, k, c => by
      cases k using Fin.cases with
      | zero =>
          simp only [sumFinInt, ↓reduceIte]
          have hrest : sumFinInt (fun i : Fin n => if i.succ = (0 : Fin (n + 1)) then c else 0) = 0 := by
            rw [sumFinInt_congr (g := fun _ => (0 : Int)) (fun i => by simp [Fin.succ_ne_zero])]
            exact sumFinInt_const_zero
          rw [hrest]; omega
      | succ k' =>
          simp only [sumFinInt]
          have h0 : ¬ ((0 : Fin (n + 1)) = k'.succ) := (Fin.succ_ne_zero k').symm
          simp only [h0, ↓reduceIte]
          have hrest : sumFinInt (fun i : Fin n => if i.succ = k'.succ then c else 0) =
              sumFinInt (fun i : Fin n => if i = k' then c else 0) :=
            sumFinInt_congr (fun i => by simp [Fin.succ_inj])
          rw [hrest, sumFinInt_single k' c]; omega

/-! ## Group 1: `U1.1` Proofs -/

theorem thm_u1_1_rate11_bijection_zero_gain_and_state_shrink
    {α β : Type} (φ : α → α) (ψ : α → α)
    (h_left : ∀ u, ψ (φ u) = u) (h_right : ∀ u, φ (ψ u) = u)
    (d : α × β → Rat) (S s_u s_c : Nat)
    (h_budget : s_c + s_u = S) (h_su : 0 < s_u) :
    (∀ r : Rat, (∃ u c, d (φ u, c) = r) ↔ (∃ u c, d (u, c) = r)) ∧
    (∀ r : Rat, (∃ u c, d (φ u, c) ≤ r) ↔ (∃ u c, d (u, c) ≤ r)) ∧
    s_c < S ∧
    2 * 2 ^ s_c ≤ 2 ^ (s_c + s_u) := by
  have _ := h_left
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro r
    constructor
    · rintro ⟨u, c, h⟩; exact ⟨φ u, c, h⟩
    · rintro ⟨u, c, h⟩; exact ⟨ψ u, c, by rw [h_right u]; exact h⟩
  · intro r
    constructor
    · rintro ⟨u, c, h⟩; exact ⟨φ u, c, h⟩
    · rintro ⟨u, c, h⟩; exact ⟨ψ u, c, by rw [h_right u]; exact h⟩
  · omega
  · rw [Nat.pow_add]
    have hpow : 2 ≤ 2 ^ s_u := by
      have h1 : 2 ^ 1 ≤ 2 ^ s_u := Nat.pow_le_pow_right (by omega) h_su
      simpa using h1
    calc 2 * 2 ^ s_c = 2 ^ s_c * 2 := Nat.mul_comm 2 (2 ^ s_c)
      _ ≤ 2 ^ s_c * 2 ^ s_u := Nat.mul_le_mul_left (2 ^ s_c) hpow

theorem thm_u1_1_parallel_distance_offset_binary_and_origin_gapped
    (R_c : Nat) (hRc : 1 ≤ R_c)
    (Δ r0 a b : Rat) (hΔ : 0 < Δ)
    (hr0 : Δ ≤ r0) (ha : r0 ≤ a) (hb : r0 ≤ b) :
    (((2 ^ R_c : Nat) : Rat) * Δ) * (((2 ^ R_c : Nat) : Rat) * Δ) =
      rpow 4 R_c * (Δ * Δ) ∧
    4 * (Δ * Δ) ≤ rpow 4 R_c * (Δ * Δ) ∧
    4 * (Δ * Δ) ≤ (a + b) * (a + b) ∧
    (∀ r : Rat, 0 ≤ r → (4 * (Δ * Δ) ≤ (r + r) * (r + r) ↔ Δ ≤ r)) := by
  have hpow4 : ∀ t : Nat, 1 ≤ t → (4 : Rat) ≤ rpow (4 : Rat) t := by
    intro t ht
    induction t with
    | zero => omega
    | succ k ih =>
        cases k with
        | zero => simp [rpow]
        | succ k' =>
            have hk : (4 : Rat) ≤ rpow 4 (k' + 1) := ih (by omega)
            have hstep : rpow (4 : Rat) (k' + 2) = 4 * rpow 4 (k' + 1) := rfl
            rw [hstep]; grind
  have hpow4_Rc : (4 : Rat) ≤ rpow (4 : Rat) R_c := hpow4 R_c hRc
  have h24 : rpow (2 : Rat) R_c * rpow (2 : Rat) R_c = rpow (4 : Rat) R_c := by
    rw [← rpow_mul_distrib]
    have h4 : (2 : Rat) * 2 = 4 := by grind
    rw [h4]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [rpow_two_eq_natCast]
    calc (rpow 2 R_c * Δ) * (rpow 2 R_c * Δ)
        = (rpow 2 R_c * rpow 2 R_c) * (Δ * Δ) := by grind
      _ = rpow 4 R_c * (Δ * Δ) := by rw [h24]
  · have hΔ2 : 0 ≤ Δ * Δ := sq_nonneg Δ
    have hdiff : 0 ≤ (rpow 4 R_c - 4) * (Δ * Δ) := Rat.mul_nonneg (by grind) hΔ2
    grind
  · have hab : 2 * Δ ≤ a + b := by grind
    have h1 : 0 ≤ (a + b - 2 * Δ) * (a + b + 2 * Δ) :=
      Rat.mul_nonneg (by grind) (by grind)
    grind
  · intro r hr
    constructor
    · intro h
      by_cases hlt : Δ ≤ r
      · exact hlt
      · exfalso
        have h1 : 0 < (Δ - r) * (Δ + r) := Rat.mul_pos (by grind) (by grind)
        grind
    · intro hle
      have h1 : 0 ≤ (r - Δ) * (r + Δ) := Rat.mul_nonneg (by grind) (by grind)
      grind

theorem thm_u1_1_negctrl_4pam_no_4x_gain :
    let pos : Fin 2 → Rat := fun i => if i.val = 0 then 1 else 3
    let neg : Fin 2 → Rat := fun i => if i.val = 0 then -3 else -1
    let d_intra_sq : Rat := (pos 1 - pos 0) * (pos 1 - pos 0)
    let d_inter_sq : Rat := (pos 0 - neg 1) * (pos 0 - neg 1)
    d_intra_sq = 4 ∧
    (neg 1 - neg 0) * (neg 1 - neg 0) = d_intra_sq ∧
    pos 0 < pos 1 - pos 0 ∧
    (∀ i j : Fin 2, d_inter_sq ≤ (pos i - neg j) * (pos i - neg j)) ∧
    d_inter_sq = 4 ∧
    d_inter_sq / d_intra_sq = 1 ∧
    d_inter_sq / d_intra_sq < 4 := by
  dsimp only
  have h0v : (0 : Fin 2).val = 0 := rfl
  have h1v : (1 : Fin 2).val = 1 := rfl
  refine ⟨by rw [h0v, h1v]; grind, by rw [h0v, h1v]; grind, by rw [h0v, h1v]; grind, ?_,
    by rw [h0v, h1v]; grind, by rw [h0v, h1v]; grind, by rw [h0v, h1v]; grind⟩
  intro i j
  cases i using Fin.cases with
  | zero =>
      cases j using Fin.cases with
      | zero => rw [h0v, h1v]; grind
      | succ j' =>
          cases j' using Fin.cases with
          | zero =>
              have hs1 : (Fin.succ (0 : Fin 1)).val = 1 := rfl
              rw [h0v, h1v, hs1]; grind
          | succ j'' => exact Fin.elim0 j''
  | succ i' =>
      cases i' using Fin.cases with
      | zero =>
          have hs1 : (Fin.succ (0 : Fin 1)).val = 1 := rfl
          cases j using Fin.cases with
          | zero => rw [h0v, h1v, hs1]; grind
          | succ j' =>
              cases j' using Fin.cases with
              | zero => rw [h0v, h1v, hs1]; grind
              | succ j'' => exact Fin.elim0 j''
      | succ i'' => exact Fin.elim0 i''

theorem thm_u1_1_msb_vs_lsb_crossover_and_floor
    (η D_inter D_intra σ2 : Rat)
    (h_intra : 0 ≤ D_intra) (h_inter : 0 < D_inter) (h_sig : 0 < σ2) :
    (distLSB D_inter D_intra < distMSB η D_inter D_intra ↔
      (1 - η) * D_inter < ((3 : Rat) / 4) * D_intra) ∧
    (distLSB D_inter D_intra < distMSB 0 D_inter D_intra ↔
      D_inter < ((3 : Rat) / 4) * D_intra) ∧
    (distLSB D_inter D_intra < distMSB ((1 : Rat) / 4) D_inter D_intra ↔
      D_inter < D_intra) ∧
    D_inter ≤ distLSB D_inter D_intra ∧
    σ2 / distLSB D_inter D_intra ≤ σ2 / D_inter := by
  unfold distLSB distMSB
  refine ⟨by grind, by grind, by grind, by grind, ?_⟩
  have hlsb_pos : 0 < D_inter + ((1 : Rat) / 4) * D_intra := by grind
  rw [rat_div_le_iff hlsb_pos]
  have hmul : 0 ≤ (σ2 / D_inter) * (((1 : Rat) / 4) * D_intra) :=
    Rat.mul_nonneg (rat_div_nonneg (by grind) h_inter) (by grind)
  have hcancel : (σ2 / D_inter) * D_inter = σ2 := rat_div_mul_cancel (by grind)
  grind

/-! ## Group 2: `U2.4` Proofs -/

theorem thm_u2_4_sylvester_kronecker_cancellation
    {m k : Nat} (Hm : Fin m → Fin m → Int) (Hk : Fin k → Fin k → Int)
    (hHk : ∀ i j : Fin k, matMulInt Hk Hk i j = scaleMatInt (k : Int) (idMatInt k) i j) :
    ∀ p q : Fin m × Fin k,
      kronMulInt (kronInt Hm Hk) (kronInt (idMatInt m) Hk) p q =
        (k : Int) * kronInt Hm (idMatInt k) p q := by
  intro p q
  unfold kronMulInt kronInt
  have hinner : ∀ t1 : Fin m,
      sumFinInt (fun t2 => (Hm p.1 t1 * Hk p.2 t2) * (idMatInt m t1 q.1 * Hk t2 q.2)) =
        (Hm p.1 t1 * idMatInt m t1 q.1) * ((k : Int) * idMatInt k p.2 q.2) := by
    intro t1
    have h1 : sumFinInt (fun t2 => (Hm p.1 t1 * Hk p.2 t2) * (idMatInt m t1 q.1 * Hk t2 q.2)) =
        sumFinInt (fun t2 => (Hm p.1 t1 * idMatInt m t1 q.1) * (Hk p.2 t2 * Hk t2 q.2)) :=
      sumFinInt_congr (fun t2 => by grind)
    rw [h1, sumFinInt_mul_left]
    have hmul := hHk p.2 q.2
    unfold matMulInt scaleMatInt at hmul
    rw [hmul]
  rw [sumFinInt_congr hinner]
  have houter : sumFinInt (fun t1 => (Hm p.1 t1 * idMatInt m t1 q.1) * ((k : Int) * idMatInt k p.2 q.2)) =
      sumFinInt (fun t1 => if t1 = q.1 then Hm p.1 q.1 * ((k : Int) * idMatInt k p.2 q.2) else 0) := by
    apply sumFinInt_congr
    intro t1
    unfold idMatInt
    by_cases ht : t1 = q.1
    · subst ht; simp
    · simp [ht]
  rw [houter, sumFinInt_single]
  grind

theorem thm_u2_4_sylvester_H2_witness :
    ∀ i j : Fin 2, matMulInt H2Int H2Int i j = scaleMatInt 2 (idMatInt 2) i j := by
  decide

private theorem hadamard_dot_sq_le_add_tail
    {n : Nat} (u w : Fin (n + 1) → Rat) (M : Rat)
    (hu : ∀ i, u i * u i = 1) (hM : 0 ≤ M) (hw0 : rabs (w 0) ≤ M) :
    dot u w * dot u w ≤ (M + rabs (dot (fun j : Fin n => u j.succ) (fun j : Fin n => w j.succ))) *
      (M + rabs (dot (fun j : Fin n => u j.succ) (fun j : Fin n => w j.succ))) := by
  let ut : Fin n → Rat := fun j => u j.succ
  let wt : Fin n → Rat := fun j => w j.succ
  have hu0_abs : rabs (u 0) = 1 := rabs_eq_one_of_sq_eq_one (hu 0)
  have hhead_abs : rabs (u 0 * w 0) ≤ M := by
    rw [rabs_mul, hu0_abs]; grind
  have hdot_eq : dot u w = u 0 * w 0 + dot ut wt := rfl
  have hdot_abs : rabs (dot u w) ≤ M + rabs (dot ut wt) := by
    rw [hdot_eq]
    have htri := rabs_add_le (u 0 * w 0) (dot ut wt)
    grind
  rw [← rabs_sq (dot u w)]
  have hnn1 := rabs_nonneg (dot u w)
  have hnn2 := rabs_nonneg (dot ut wt)
  have hprod : 0 ≤ (M + rabs (dot ut wt) - rabs (dot u w)) *
      (M + rabs (dot ut wt) + rabs (dot u w)) :=
    Rat.mul_nonneg (by grind) (by grind)
  grind

theorem thm_u2_4_hadamard_spike_bound_and_contraction
    {n : Nat} (u w : Fin (n + 1) → Rat) (M a : Rat)
    (hu : ∀ i, u i * u i = 1)
    (hM : 0 ≤ M) (hw0 : rabs (w 0) ≤ M)
    (ha : 0 ≤ a)
    (h_tail : (n : Rat) * normSq (fun j : Fin n => w j.succ) ≤ a * a) :
    dot u w * dot u w ≤ (M + a) * (M + a) := by
  let ut : Fin n → Rat := fun j => u j.succ
  let wt : Fin n → Rat := fun j => w j.succ
  have hcs := cauchy_schwarz ut wt
  have hnut : normSq ut = (n : Rat) := by
    unfold normSq dot ut
    rw [sumFin_congr (g := fun _ => (1 : Rat)) (fun j => hu j.succ), sumFin_const]
    grind
  rw [hnut] at hcs
  have htail_abs : rabs (dot ut wt) ≤ a := by
    have hsq : rabs (dot ut wt) * rabs (dot ut wt) ≤ a * a := by
      rw [rabs_sq]; grind
    by_cases hle : rabs (dot ut wt) ≤ a
    · exact hle
    · exfalso
      have hrnn := rabs_nonneg (dot ut wt)
      have hprod : 0 < (rabs (dot ut wt) - a) * (rabs (dot ut wt) + a) :=
        Rat.mul_pos (by grind) (by grind)
      grind
  have hbase := hadamard_dot_sq_le_add_tail u w M hu hM hw0
  have hnn := rabs_nonneg (dot ut wt)
  have hmono : 0 ≤ (a - rabs (dot ut wt)) * (2 * M + a + rabs (dot ut wt)) :=
    Rat.mul_nonneg (by grind) (by grind)
  grind

theorem thm_u2_4_hadamard_spike_contraction_sharp
    {n : Nat} (u w : Fin (n + 1) → Rat) (M : Rat)
    (hn : 3 ≤ n) (hu : ∀ i, u i * u i = 1)
    (hM : 0 < M) (hw0 : rabs (w 0) ≤ M)
    (hdom : (n : Rat) * normSq (fun j : Fin n => w j.succ) ≤
      (((n + 1 : Nat) : Rat) / 4) * (M * M)) :
    (dot u w * dot u w) / ((n + 1 : Nat) : Rat) ≤ M * M ∧
    ((n : Rat) * normSq (fun j : Fin n => w j.succ) <
      (((n + 1 : Nat) : Rat) / 4) * (M * M) →
      (dot u w * dot u w) / ((n + 1 : Nat) : Rat) < M * M) ∧
    (4 ≤ n → (dot u w * dot u w) / ((n + 1 : Nat) : Rat) < M * M) := by
  let ut : Fin n → Rat := fun j => u j.succ
  let wt : Fin n → Rat := fun j => w j.succ
  let a : Rat := rabs (dot ut wt)
  let G : Rat := ((n + 1 : Nat) : Rat)
  have hG4 : (4 : Rat) ≤ G := by
    have hnat : 4 ≤ n + 1 := by omega
    exact Rat.natCast_le_natCast.mpr hnat
  have hG_pos : 0 < G := by grind
  have ha : 0 ≤ a := rabs_nonneg _
  have hcs := cauchy_schwarz ut wt
  have hnut : normSq ut = (n : Rat) := by
    unfold normSq dot ut
    rw [sumFin_congr (g := fun _ => (1 : Rat)) (fun j => hu j.succ), sumFin_const]
    grind
  rw [hnut] at hcs
  have ha_sq : a * a ≤ (n : Rat) * normSq wt := by
    unfold a; rw [rabs_sq]; exact hcs
  have hbase : dot u w * dot u w ≤ (M + a) * (M + a) :=
    hadamard_dot_sq_le_add_tail u w M hu (by grind) hw0
  have hM2 : 0 < M * M := Rat.mul_pos hM hM
  have hM4 : 0 < (M * M) * (M * M) := Rat.mul_pos hM2 hM2
  have h3G_pos : 0 < ((3 : Rat) * G / 4 - 1) * (M * M) :=
    Rat.mul_pos (by grind) hM2
  -- Key algebraic identity: `(3G/4 - 1)^2 - G = (G - 4)(9G - 4)/16`.
  have hkey : (((3 : Rat) * G / 4 - 1) * ((3 : Rat) * G / 4 - 1)) - G =
      (G - 4) * (9 * G - 4) / 16 := by grind
  have hMa_sq_le : (2 * M * a) * (2 * M * a) ≤ G * ((M * M) * (M * M)) := by
    have ha_le : a * a ≤ (G / 4) * (M * M) := by grind
    have hdiff : 0 ≤ (4 * (M * M)) * ((G / 4) * (M * M) - a * a) :=
      Rat.mul_nonneg (by grind) (by grind)
    grind
  refine ⟨?_, ?_, ?_⟩
  · -- Weak contraction for `G ≥ 4`
    rw [rat_div_le_iff hG_pos]
    have hfac : 0 ≤ (G - 4) * (9 * G - 4) / 16 :=
      rat_div_nonneg (Rat.mul_nonneg (by grind) (by grind)) (by grind)
    have hrhs_sq : G * ((M * M) * (M * M)) ≤
        (((3 : Rat) * G / 4 - 1) * (M * M)) * (((3 : Rat) * G / 4 - 1) * (M * M)) := by
      have hd : 0 ≤ (((3 : Rat) * G / 4 - 1) * ((3 : Rat) * G / 4 - 1) - G) *
          ((M * M) * (M * M)) := Rat.mul_nonneg (by grind) (by grind)
      grind
    have h2Ma_le : 2 * M * a ≤ ((3 : Rat) * G / 4 - 1) * (M * M) := by
      by_cases hle : 2 * M * a ≤ ((3 : Rat) * G / 4 - 1) * (M * M)
      · exact hle
      · exfalso
        have h1 : 0 < (2 * M * a - ((3 : Rat) * G / 4 - 1) * (M * M)) *
            (2 * M * a + ((3 : Rat) * G / 4 - 1) * (M * M)) :=
          Rat.mul_pos (by grind) (by have := Rat.mul_nonneg (by grind : (0 : Rat) ≤ 2 * M) ha; grind)
        grind
    grind
  · -- Strict contraction when `(n : Rat) * S_tail < (G / 4) * M^2`
    intro hstrict
    rw [rat_div_lt_iff hG_pos]
    have ha_lt : a * a < (G / 4) * (M * M) := by grind
    have hMa_sq_lt : (2 * M * a) * (2 * M * a) < G * ((M * M) * (M * M)) := by
      have hd : 0 < (4 * (M * M)) * ((G / 4) * (M * M) - a * a) :=
        Rat.mul_pos (by grind) (by grind)
      grind
    have hfac : 0 ≤ (G - 4) * (9 * G - 4) / 16 :=
      rat_div_nonneg (Rat.mul_nonneg (by grind) (by grind)) (by grind)
    have hrhs_sq : G * ((M * M) * (M * M)) ≤
        (((3 : Rat) * G / 4 - 1) * (M * M)) * (((3 : Rat) * G / 4 - 1) * (M * M)) := by
      have hd : 0 ≤ (((3 : Rat) * G / 4 - 1) * ((3 : Rat) * G / 4 - 1) - G) *
          ((M * M) * (M * M)) := Rat.mul_nonneg (by grind) (by grind)
      grind
    have h2Ma_lt : 2 * M * a < ((3 : Rat) * G / 4 - 1) * (M * M) := by
      by_cases hlt : 2 * M * a < ((3 : Rat) * G / 4 - 1) * (M * M)
      · exact hlt
      · exfalso
        have h1 : 0 ≤ (2 * M * a - ((3 : Rat) * G / 4 - 1) * (M * M)) *
            (2 * M * a + ((3 : Rat) * G / 4 - 1) * (M * M)) :=
          Rat.mul_nonneg (by grind) (by have := Rat.mul_nonneg (by grind : (0 : Rat) ≤ 2 * M) ha; grind)
        grind
    grind
  · -- Strict contraction for `G ≥ 5` (`4 ≤ n`)
    intro hn4
    rw [rat_div_lt_iff hG_pos]
    have hG5 : (5 : Rat) ≤ G := by
      have hnat : 5 ≤ n + 1 := by omega
      exact Rat.natCast_le_natCast.mpr hnat
    have hfac : 0 < (G - 4) * (9 * G - 4) / 16 :=
      rat_div_pos (Rat.mul_pos (by grind) (by grind)) (by grind)
    have hrhs_sq : G * ((M * M) * (M * M)) <
        (((3 : Rat) * G / 4 - 1) * (M * M)) * (((3 : Rat) * G / 4 - 1) * (M * M)) := by
      have hd : 0 < (((3 : Rat) * G / 4 - 1) * ((3 : Rat) * G / 4 - 1) - G) *
          ((M * M) * (M * M)) := Rat.mul_pos (by grind) hM4
      grind
    have h2Ma_lt : 2 * M * a < ((3 : Rat) * G / 4 - 1) * (M * M) := by
      by_cases hlt : 2 * M * a < ((3 : Rat) * G / 4 - 1) * (M * M)
      · exact hlt
      · exfalso
        have h1 : 0 ≤ (2 * M * a - ((3 : Rat) * G / 4 - 1) * (M * M)) *
            (2 * M * a + ((3 : Rat) * G / 4 - 1) * (M * M)) :=
          Rat.mul_nonneg (by grind) (by have := Rat.mul_nonneg (by grind : (0 : Rat) ≤ 2 * M) ha; grind)
        grind
    grind

theorem thm_u2_4_hadamard_g4_boundary_witness :
    let u : Fin 4 → Rat := fun _ => 1
    let w : Fin 4 → Rat := fun i => if i.val = 0 then 3 else 1
    (∀ i, u i * u i = 1) ∧
    (3 : Rat) * normSq (fun j : Fin 3 => w j.succ) = ((4 : Rat) / 4) * (3 * 3) ∧
    (dot u w * dot u w) / 4 = 3 * 3 := by
  dsimp only
  refine ⟨fun _ => by grind, ?_, ?_⟩
  · unfold normSq dot sumFin; simp [sumFin]; grind
  · unfold dot sumFin; simp [sumFin]; grind

theorem thm_u2_4_negctrl_hadamard_ones_blowup
    (g : Nat) (hg : 0 < g) :
    let ones : Fin g → Rat := fun _ => 1
    (dot ones ones * dot ones ones) / (g : Rat) = (g : Rat) := by
  dsimp only
  have hdot : dot (fun (_ : Fin g) => (1 : Rat)) (fun (_ : Fin g) => (1 : Rat)) = (g : Rat) := by
    unfold dot
    rw [sumFin_congr (g := fun _ => (1 : Rat)) (fun _ => by grind), sumFin_const]
    grind
  rw [hdot]
  have hg_pos : (0 : Rat) < (g : Rat) := natCast_pos hg
  exact (rat_div_eq_iff (by grind)).mpr rfl

theorem thm_u2_4_tucker2_private_perm_invariance_and_factoring
    {d_model r d_ff A : Nat}
    (B_sh : Fin d_model → Fin r → Rat)
    (C : Fin A → Fin r → Fin d_ff → Rat)
    (a : Fin A → Fin d_ff → Rat)
    (w : Fin A → Rat)
    (π π_inv : Fin A → Fin d_ff → Fin d_ff)
    (h_left : ∀ e j, π_inv e (π e j) = j)
    (h_right : ∀ e j, π e (π_inv e j) = j) :
    (∀ e i, tucker2Expert B_sh (fun k j => C e k (π e j)) (fun j => a e (π e j)) i =
      tucker2Expert B_sh (C e) (a e) i) ∧
    (∀ i, sumFin (fun e => w e * tucker2Expert B_sh (C e) (a e) i) =
      sumFin (fun k => B_sh i k * sumFin (fun e => w e * sumFin (fun j => C e k j * a e j)))) := by
  constructor
  · intro e i
    unfold tucker2Expert
    apply sumFin_congr
    intro k
    rw [sumFin_perm (fun j => C e k j * a e j) (π e) (π_inv e) (h_left e) (h_right e)]
  · intro i
    unfold tucker2Expert
    have h1 : sumFin (fun e => w e * sumFin (fun k => B_sh i k * sumFin (fun j => C e k j * a e j))) =
        sumFin (fun e => sumFin (fun k => w e * (B_sh i k * sumFin (fun j => C e k j * a e j)))) :=
      sumFin_congr (fun e => (sumFin_mul_left (w e) _).symm)
    rw [h1, sumFin_swap]
    apply sumFin_congr
    intro k
    rw [← sumFin_mul_left (B_sh i k)]
    exact sumFin_congr (fun e => by grind)

private theorem share_lt_of_denom_gt {a b1 b2 : Rat}
    (ha : 0 < a) (hb1 : 0 < b1) (hb2 : 0 < b2) (h : b2 < b1) :
    a / (a + b1) < a / (a + b2) := by
  have hd1 : 0 < a + b1 := by grind
  have hd2 : 0 < a + b2 := by grind
  rw [rat_div_lt_div_iff hd1 hd2]
  have hdiff : 0 < a * (b1 - b2) := Rat.mul_pos ha (by grind)
  grind

private theorem share_lt_of_num_lt {a1 a2 b : Rat}
    (ha1 : 0 < a1) (hb : 0 < b) (h : a1 < a2) :
    a1 / (a1 + b) < a2 / (a2 + b) := by
  have hd1 : 0 < a1 + b := by grind
  have hd2 : 0 < a2 + b := by grind
  rw [rat_div_lt_div_iff hd1 hd2]
  have hdiff : 0 < b * (a2 - a1) := Rat.mul_pos hb (by grind)
  grind

private theorem two_pow_sub_one_pos {b : Nat} (hb : 1 ≤ b) :
    (0 : Rat) < ((2 ^ b - 1 : Nat) : Rat) := by
  have h1 : 2 ≤ 2 ^ b := by
    have h := Nat.pow_le_pow_right (by omega : 1 ≤ 2) hb
    simpa using h
  exact natCast_pos (by omega)

private theorem two_pow_sub_one_lt {b1 b2 : Nat} (hb12 : b1 < b2) :
    ((2 ^ b1 - 1 : Nat) : Rat) < ((2 ^ b2 - 1 : Nat) : Rat) := by
  have hpow : 2 ^ b1 < 2 ^ b2 := Nat.pow_lt_pow_right (by omega) hb12
  have hge : 1 ≤ 2 ^ b1 := Nat.one_le_two_pow
  exact Rat.natCast_lt_natCast.mpr (by omega)

/-- `U2.4(3)`: Full affine `(scale + w_min)` metadata MSE share crossover (note: `FP16`
    scales in `BF16` linear `gather_qmm` trigger silent `FP32` upcast hazards and are forbidden). -/
theorem thm_u2_4_full_affine_metadata_crossover
    (C u : Rat) (hC : 0 < C) (hu : 0 < u)
    (b1 b2 g1 g2 : Nat) (hb1 : 1 ≤ b1) (hb12 : b1 < b2)
    (hg1 : 1 ≤ g1) (hg12 : g1 < g2) :
    affineElemMetaShare C u b1 < affineElemMetaShare C u b2 ∧
    affineMeanMetaShare u g1 b1 < affineMeanMetaShare u g1 b2 ∧
    affineMeanMetaShare u g1 b1 < affineMeanMetaShare u g2 b1 ∧
    scaleOnlyElemMetaShare C u b1 < affineElemMetaShare C u b1 ∧
    scaleOnlyMeanMetaShare u g1 b1 < affineMeanMetaShare u g1 b1 ∧
    affineElemMetaShare ((11 : Rat) / 5) ((1 : Rat) / 128) 4 < (1 : Rat) / 100 ∧
    (10 : Rat) / 100 < affineElemMetaShare ((11 : Rat) / 5) ((1 : Rat) / 128) 6 ∧
    (65 : Rat) / 100 < affineElemMetaShare ((11 : Rat) / 5) ((1 : Rat) / 128) 8 ∧
    (18 : Rat) / 100 < affineMeanMetaShare ((1 : Rat) / 128) 32 4 ∧
    affineMeanMetaShare ((1 : Rat) / 128) 32 4 < (19 : Rat) / 100 ∧
    (75 : Rat) / 100 < affineMeanMetaShare ((1 : Rat) / 128) 32 6 ∧
    (98 : Rat) / 100 < affineMeanMetaShare ((1 : Rat) / 128) 32 8 := by
  have hC2 : 0 < C * C := Rat.mul_pos hC hC
  have hu2 : 0 < u * u := Rat.mul_pos hu hu
  have hL1 : (0 : Rat) < ((2 ^ b1 - 1 : Nat) : Rat) := two_pow_sub_one_pos hb1
  have hL2 : (0 : Rat) < ((2 ^ b2 - 1 : Nat) : Rat) := two_pow_sub_one_pos (by omega)
  have hL12 : ((2 ^ b1 - 1 : Nat) : Rat) < ((2 ^ b2 - 1 : Nat) : Rat) :=
    two_pow_sub_one_lt hb12
  have hLsq_lt : ((2 ^ b1 - 1 : Nat) : Rat) * ((2 ^ b1 - 1 : Nat) : Rat) <
      ((2 ^ b2 - 1 : Nat) : Rat) * ((2 ^ b2 - 1 : Nat) : Rat) := by
    have hd : 0 < (((2 ^ b2 - 1 : Nat) : Rat) - ((2 ^ b1 - 1 : Nat) : Rat)) *
        (((2 ^ b2 - 1 : Nat) : Rat) + ((2 ^ b1 - 1 : Nat) : Rat)) :=
      Rat.mul_pos (by grind) (by grind)
    grind
  have hL1sq : 0 < ((2 ^ b1 - 1 : Nat) : Rat) * ((2 ^ b1 - 1 : Nat) : Rat) := Rat.mul_pos hL1 hL1
  have hL2sq : 0 < ((2 ^ b2 - 1 : Nat) : Rat) * ((2 ^ b2 - 1 : Nat) : Rat) := Rat.mul_pos hL2 hL2
  have hg1_pos : (0 : Rat) < (g1 : Rat) := natCast_pos (by omega)
  have hg2_pos : (0 : Rat) < (g2 : Rat) := natCast_pos (by omega)
  have hg12_rat : (g1 : Rat) < (g2 : Rat) := Rat.natCast_lt_natCast.mpr hg12
  refine ⟨?_, ?_, ?_, ?_, ?_,
    by unfold affineElemMetaShare; grind,
    by unfold affineElemMetaShare; grind,
    by unfold affineElemMetaShare; grind,
    by unfold affineMeanMetaShare; grind,
    by unfold affineMeanMetaShare; grind,
    by unfold affineMeanMetaShare; grind,
    by unfold affineMeanMetaShare; grind⟩
  · unfold affineElemMetaShare; dsimp only
    apply share_lt_of_denom_gt (Rat.mul_pos (by grind) hu2)
      (rat_div_pos (by grind) hL1sq) (rat_div_pos (by grind) hL2sq)
    rw [rat_div_lt_div_iff hL2sq hL1sq]
    have hd : 0 < (4 * C * C) * (((2 ^ b2 - 1 : Nat) : Rat) * ((2 ^ b2 - 1 : Nat) : Rat) -
        ((2 ^ b1 - 1 : Nat) : Rat) * ((2 ^ b1 - 1 : Nat) : Rat)) :=
      Rat.mul_pos (by grind) (by grind)
    grind
  · unfold affineMeanMetaShare; dsimp only
    apply share_lt_of_denom_gt (Rat.mul_pos (by grind) hu2)
      (rat_div_pos (by grind) hL1sq) (rat_div_pos (by grind) hL2sq)
    rw [rat_div_lt_div_iff hL2sq hL1sq]
    grind
  · unfold affineMeanMetaShare; dsimp only
    apply share_lt_of_num_lt (Rat.mul_pos (by grind) hu2)
      (rat_div_pos (by grind) hL1sq)
    have hd : 0 < (2 * (u * u)) * ((g2 : Rat) - (g1 : Rat)) :=
      Rat.mul_pos (by grind) (by grind)
    grind
  · unfold scaleOnlyElemMetaShare affineElemMetaShare; dsimp only
    apply share_lt_of_num_lt (Rat.mul_pos (by grind) hu2)
      (rat_div_pos (by grind) hL1sq)
    have hd : 0 < (C * C) * (u * u) := Rat.mul_pos hC2 hu2
    grind
  · unfold scaleOnlyMeanMetaShare affineMeanMetaShare; dsimp only
    apply share_lt_of_num_lt (Rat.mul_pos hg1_pos hu2)
      (rat_div_pos (by grind) hL1sq)
    have hd : 0 < (g1 : Rat) * (u * u) := Rat.mul_pos hg1_pos hu2
    grind

/-! ## Group 3: `U3.3` Proofs -/

theorem thm_u3_3_single_sink_boltzmann_trichotomy
    (W_N W_S : Rat) (hN : 0 < W_N) (hS : 0 < W_S) (s : Nat) :
    singleSinkOdds W_N W_S s = rpow (W_N / W_S) s ∧
    (W_N < W_S ↔ singleSinkOdds W_N W_S (s + 1) < singleSinkOdds W_N W_S s) ∧
    (W_N = W_S ↔ singleSinkOdds W_N W_S (s + 1) = singleSinkOdds W_N W_S s) ∧
    (W_S < W_N ↔ singleSinkOdds W_N W_S s < singleSinkOdds W_N W_S (s + 1)) := by
  have hS_ne : W_S ≠ 0 := by grind
  have hpow_eq : ∀ t, singleSinkOdds W_N W_S t = rpow (W_N / W_S) t := fun t => by
    unfold singleSinkOdds; exact (rpow_div hS_ne t).symm
  have hratio_pos : 0 < rpow (W_N / W_S) s := rpow_pos (rat_div_pos hN hS) s
  have hstep : singleSinkOdds W_N W_S (s + 1) = (W_N / W_S) * singleSinkOdds W_N W_S s := by
    rw [hpow_eq (s + 1), hpow_eq s, rpow]
  refine ⟨hpow_eq s, ?_, ?_, ?_⟩
  · rw [hstep, hpow_eq s]
    constructor
    · intro h
      have h1 : W_N / W_S < 1 := (rat_div_lt_iff hS).mpr (by grind)
      have hd : 0 < (1 - W_N / W_S) * rpow (W_N / W_S) s := Rat.mul_pos (by grind) hratio_pos
      grind
    · intro h
      have h1 : W_N / W_S < 1 := by
        by_cases hlt : W_N / W_S < 1
        · exact hlt
        · exfalso
          have hd : 0 ≤ (W_N / W_S - 1) * rpow (W_N / W_S) s := Rat.mul_nonneg (by grind) (by grind)
          grind
      have h2 := (rat_div_lt_iff hS).mp h1; grind
  · rw [hstep, hpow_eq s]
    constructor
    · intro h
      rw [h]
      have h1 : W_S / W_S = 1 := (rat_div_eq_iff hS_ne).mpr (by grind)
      rw [h1]; grind
    · intro h
      have h1 : (W_N / W_S - 1) * rpow (W_N / W_S) s = 0 := by grind
      have hrne : rpow (W_N / W_S) s ≠ 0 := by grind
      have hm := congrArg (fun z => z * (rpow (W_N / W_S) s)⁻¹) h1
      simp only [Rat.mul_assoc, Rat.mul_inv_cancel (rpow (W_N / W_S) s) hrne, Rat.mul_one, Rat.zero_mul] at hm
      have h2 : W_N / W_S = 1 := by grind
      have h3 := (rat_div_eq_iff hS_ne).mp h2; grind
  · rw [hstep, hpow_eq s]
    constructor
    · intro h
      have h1 : 1 < W_N / W_S := (rat_lt_div_iff hS).mpr (by grind)
      have hd : 0 < (W_N / W_S - 1) * rpow (W_N / W_S) s := Rat.mul_pos (by grind) hratio_pos
      grind
    · intro h
      have h1 : 1 < W_N / W_S := by
        by_cases hgt : 1 < W_N / W_S
        · exact hgt
        · exfalso
          have hd : 0 ≤ (1 - W_N / W_S) * rpow (W_N / W_S) s := Rat.mul_nonneg (by grind) (by grind)
          grind
      have h2 := (rat_lt_div_iff hS).mp h1; grind

private theorem rpow_antitone_of_le_one {r : Rat} (hr0 : 0 ≤ r) (hr1 : r ≤ 1)
    {T t : Nat} (hTt : T ≤ t) : rpow r t ≤ rpow r T := by
  have hstep : ∀ d : Nat, rpow r (T + d) ≤ rpow r T := by
    intro d
    induction d with
    | zero => simp [Nat.add_zero]
    | succ k ih =>
        rw [Nat.add_succ]
        change r * rpow r (T + k) ≤ rpow r T
        have hnn : 0 ≤ rpow r (T + k) := rpow_nonneg hr0 (T + k)
        have h1 : r * rpow r (T + k) ≤ rpow r (T + k) := by
          have hd : 0 ≤ (1 - r) * rpow r (T + k) := Rat.mul_nonneg (by grind) hnn
          grind
        grind
  have heq : t = T + (t - T) := by omega
  rw [heq]; exact hstep (t - T)

theorem thm_u3_3_multi_sink_monotone_and_finite_diff
    {k n : Nat} (W_N : Rat) (W_S : Fin (k + 1) → Rat) (W : Fin (n + 1) → Rat)
    (i_N : Fin (n + 1)) (s : Nat)
    (hN : 0 < W_N) (hWS : ∀ i, 0 < W_S i) (hW : ∀ j, 0 < W j) :
    ((∀ i, W_N < W_S i) → multiSinkOdds W_N W_S (s + 1) < multiSinkOdds W_N W_S s) ∧
    ((∃ i0, W_N < W_S i0) → ∀ ε : Rat, 0 < ε →
      ∃ T : Nat, ∀ t : Nat, T ≤ t → multiSinkOdds W_N W_S t < ε) ∧
    IsProbDist (boltzmannProb W s) ∧
    (boltzmannProb W (s + 1) i_N < boltzmannProb W s i_N ↔
      W i_N < expect (boltzmannProb W s) W) := by
  have hZs_pos : ∀ t, 0 < sinkPartition W_S t := fun t =>
    sumFin_pos_of_pos (fun i => rpow_pos (hWS i) t)
  have hZ_pos : ∀ t, 0 < sumFin (fun r => rpow (W r) t) := fun t =>
    sumFin_pos_of_pos (fun r => rpow_pos (hW r) t)
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro hall
    unfold multiSinkOdds
    have h1 := hZs_pos (s + 1)
    have h0 := hZs_pos s
    rw [rat_div_lt_div_iff h1 h0]
    have hWNs : 0 < rpow W_N s := rpow_pos hN s
    have hsum_lt : W_N * sinkPartition W_S s < sinkPartition W_S (s + 1) := by
      unfold sinkPartition
      rw [← sumFin_mul_left W_N]
      apply sumFin_lt_sumFin
      intro i
      change W_N * rpow (W_S i) s < W_S i * rpow (W_S i) s
      have hd : 0 < (W_S i - W_N) * rpow (W_S i) s :=
        Rat.mul_pos (by have := hall i; grind) (rpow_pos (hWS i) s)
      grind
    change (W_N * rpow W_N s) * sinkPartition W_S s < rpow W_N s * sinkPartition W_S (s + 1)
    have hd : 0 < rpow W_N s * (sinkPartition W_S (s + 1) - W_N * sinkPartition W_S s) :=
      Rat.mul_pos hWNs (by grind)
    grind
  · rintro ⟨i0, hi0⟩ ε hε
    have hr0 : 0 < W_N / W_S i0 := rat_div_pos hN (hWS i0)
    have hr1 : W_N / W_S i0 < 1 := (rat_div_lt_iff (hWS i0)).mpr (by grind)
    obtain ⟨T, hT⟩ := rat_archimedean_rpow_lt hr0 hr1 hε
    refine ⟨T, fun t hTt => ?_⟩
    have hle : multiSinkOdds W_N W_S t ≤ rpow (W_N / W_S i0) t := by
      unfold multiSinkOdds
      rw [rpow_div (by have := hWS i0; grind)]
      have hterm : rpow (W_S i0) t ≤ sinkPartition W_S t :=
        sumFin_term_le (fun i => rpow_nonneg (by have := hWS i; grind) t) i0
      have hpt : 0 < rpow (W_S i0) t := rpow_pos (hWS i0) t
      have hzt := hZs_pos t
      rw [rat_div_le_div_iff hzt hpt]
      have hd : 0 ≤ rpow W_N t * (sinkPartition W_S t - rpow (W_S i0) t) :=
        Rat.mul_nonneg (rpow_nonneg (by grind) t) (by grind)
      grind
    have hmono : rpow (W_N / W_S i0) t ≤ rpow (W_N / W_S i0) T :=
      rpow_antitone_of_le_one (by grind) (by grind) hTt
    grind
  · constructor
    · intro j
      unfold boltzmannProb
      exact rat_div_nonneg (rpow_nonneg (by have := hW j; grind) s) (hZ_pos s)
    · unfold boltzmannProb
      rw [sumFin_div_right]
      exact (rat_div_eq_iff (by have := hZ_pos s; grind)).mpr (by grind)
  · unfold boltzmannProb expect
    have hZ0 := hZ_pos s
    have hZ1 := hZ_pos (s + 1)
    have hWiN_pos : 0 < rpow (W i_N) s := rpow_pos (hW i_N) s
    have hexp_eq : sumFin (fun i => (rpow (W i) s / sumFin (fun r => rpow (W r) s)) * W i) =
        sumFin (fun r => rpow (W r) (s + 1)) / sumFin (fun r => rpow (W r) s) := by
      have h1 : sumFin (fun i => (rpow (W i) s / sumFin (fun r => rpow (W r) s)) * W i) =
          sumFin (fun i => (W i * rpow (W i) s) / sumFin (fun r => rpow (W r) s)) :=
        sumFin_congr (fun i => by rw [Rat.div_def, Rat.div_def]; grind)
      rw [h1, sumFin_div_right]; rfl
    rw [hexp_eq, rat_div_lt_div_iff hZ1 hZ0, rat_lt_div_iff hZ0]
    change (W i_N * rpow (W i_N) s) * sumFin (fun r => rpow (W r) s) <
        rpow (W i_N) s * sumFin (fun r => rpow (W r) (s + 1)) ↔
      W i_N * sumFin (fun r => rpow (W r) s) < sumFin (fun r => rpow (W r) (s + 1))
    constructor
    · intro h
      by_cases hlt : W i_N * sumFin (fun r => rpow (W r) s) < sumFin (fun r => rpow (W r) (s + 1))
      · exact hlt
      · exfalso
        have hd : 0 ≤ rpow (W i_N) s *
            (W i_N * sumFin (fun r => rpow (W r) s) - sumFin (fun r => rpow (W r) (s + 1))) :=
          Rat.mul_nonneg (by grind) (by grind)
        grind
    · intro h
      have hd : 0 < rpow (W i_N) s *
          (sumFin (fun r => rpow (W r) (s + 1)) - W i_N * sumFin (fun r => rpow (W r) s)) :=
        Rat.mul_pos hWiN_pos (by grind)
      grind

theorem thm_u3_3_negctrl_r9_multi_sink_odds_growth :
    let W_S : Fin 2 → Rat := fun _ => 1
    let W_N : Rat := (3 : Rat) / 2
    W_N < sinkPartition W_S 1 ∧
    multiSinkOdds W_N W_S 1 = (3 : Rat) / 4 ∧
    multiSinkOdds W_N W_S 2 = (9 : Rat) / 8 ∧
    multiSinkOdds W_N W_S 1 < multiSinkOdds W_N W_S 2 := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold sinkPartition; simp [sumFin, rpow]; grind
  · unfold multiSinkOdds sinkPartition; simp [sumFin, rpow]; grind
  · unfold multiSinkOdds sinkPartition; simp [sumFin, rpow]; grind
  · unfold multiSinkOdds sinkPartition; simp [sumFin, rpow]; grind

theorem thm_u3_3_dual_gate_feasibility_iff
    (W_N W_S W_D p_0 : Rat) (L s : Nat)
    (hN : 0 < W_N) (hS : 0 < W_S) (hD : 0 < W_D)
    (hL : 1 ≤ L) (hp0 : 0 < p_0) (hp1 : p_0 < 1) (hs : 2 ≤ s) :
    ((∃ B : Rat, 0 < B ∧
        W_N / W_S < rpow W_N s / (B * W_S) ∧
        p_0 ≤ (B * W_S) / (B * W_S + (L : Rat) * rpow W_D s)) ↔
      p_0 * (L : Rat) * rpow W_D s < rpow W_N (s - 1) * W_S * (1 - p_0)) ∧
    (W_N ≤ 1 → ¬ (W_N / W_S < rpow W_N s / (1 * W_S))) := by
  have hs_eq : s = (s - 1) + 1 := by omega
  have hWN_split : rpow W_N s = W_N * rpow W_N (s - 1) := by
    conv => lhs; rw [hs_eq]
    rfl
  have hL_pos : (0 : Rat) < (L : Rat) := natCast_pos (by omega)
  have hWDs_pos : 0 < rpow W_D s := rpow_pos hD s
  have hLWDs_pos : 0 < (L : Rat) * rpow W_D s := Rat.mul_pos hL_pos hWDs_pos
  have hWNs1_pos : 0 < rpow W_N (s - 1) := rpow_pos hN (s - 1)
  have hgate1_iff : ∀ B : Rat, 0 < B →
      (W_N / W_S < rpow W_N s / (B * W_S) ↔ B < rpow W_N (s - 1)) := by
    intro B hB
    have hBS : 0 < B * W_S := Rat.mul_pos hB hS
    rw [rat_div_lt_div_iff hS hBS, hWN_split]
    constructor
    · intro h
      by_cases hlt : B < rpow W_N (s - 1)
      · exact hlt
      · exfalso
        have hd : 0 ≤ (W_N * W_S) * (B - rpow W_N (s - 1)) :=
          Rat.mul_nonneg (by have := Rat.mul_pos hN hS; grind) (by grind)
        grind
    · intro h
      have hd : 0 < (W_N * W_S) * (rpow W_N (s - 1) - B) :=
        Rat.mul_pos (Rat.mul_pos hN hS) (by grind)
      grind
  have hgate2_iff : ∀ B : Rat, 0 < B →
      (p_0 ≤ (B * W_S) / (B * W_S + (L : Rat) * rpow W_D s) ↔
        p_0 * (L : Rat) * rpow W_D s ≤ B * W_S * (1 - p_0)) := by
    intro B hB
    have hden : 0 < B * W_S + (L : Rat) * rpow W_D s := by
      have := Rat.mul_pos hB hS; grind
    rw [rat_le_div_iff hden]
    have hlin : B * W_S - p_0 * (B * W_S + (L : Rat) * rpow W_D s) =
        B * W_S * (1 - p_0) - p_0 * (L : Rat) * rpow W_D s := by
      have hgen : ∀ a b c d : Rat, a - b * (a + c * d) = a * (1 - b) - b * c * d := by
        intro a b c d; grind
      exact hgen (B * W_S) p_0 (L : Rat) (rpow W_D s)
    constructor
    · intro h
      have h0 : 0 ≤ B * W_S - p_0 * (B * W_S + (L : Rat) * rpow W_D s) := by grind
      rw [hlin] at h0; grind
    · intro h
      have h0 : 0 ≤ B * W_S * (1 - p_0) - p_0 * (L : Rat) * rpow W_D s := by grind
      rw [← hlin] at h0; grind
  constructor
  · constructor
    · rintro ⟨B, hB, hg1, hg2⟩
      have hB_lt : B < rpow W_N (s - 1) := (hgate1_iff B hB).mp hg1
      have hB_ge : p_0 * (L : Rat) * rpow W_D s ≤ B * W_S * (1 - p_0) := (hgate2_iff B hB).mp hg2
      have hstep : B * (W_S * (1 - p_0)) < rpow W_N (s - 1) * (W_S * (1 - p_0)) := by
        have hd : 0 < (rpow W_N (s - 1) - B) * (W_S * (1 - p_0)) :=
          Rat.mul_pos (by grind) (Rat.mul_pos hS (by grind))
        grind
      grind
    · intro hcond
      have hdenom_pos : 0 < W_S * (1 - p_0) := Rat.mul_pos hS (by grind)
      let lo : Rat := (p_0 * (L : Rat) * rpow W_D s) / (W_S * (1 - p_0))
      let hi : Rat := rpow W_N (s - 1)
      have hlo_pos : 0 < lo := rat_div_pos (Rat.mul_pos (Rat.mul_pos hp0 hL_pos) hWDs_pos) hdenom_pos
      have hlo_lt_hi : lo < hi := (rat_div_lt_iff hdenom_pos).mpr (by grind)
      let B : Rat := (lo + hi) / 2
      have hB_pos : 0 < B := by unfold B; grind
      refine ⟨B, hB_pos, (hgate1_iff B hB_pos).mpr (by unfold B; grind),
        (hgate2_iff B hB_pos).mpr ?_⟩
      have hlo_le_B : lo ≤ B := by unfold B; grind
      have hlo_mul : lo * (W_S * (1 - p_0)) = p_0 * (L : Rat) * rpow W_D s :=
        rat_div_mul_cancel (by grind)
      have hd : 0 ≤ (B - lo) * (W_S * (1 - p_0)) := Rat.mul_nonneg (by grind) (by grind)
      grind
  · intro hle1 hlt
    have h1 : (1 : Rat) < rpow W_N (s - 1) := (hgate1_iff 1 (by grind)).mp hlt
    have hpow_le : ∀ t : Nat, rpow W_N t ≤ 1 := by
      intro t
      induction t with
      | zero => simp [rpow]
      | succ k ih =>
          simp only [rpow]
          have hd : 0 ≤ W_N * (1 - rpow W_N k) := Rat.mul_nonneg (by grind) (by grind)
          grind
    have h2 := hpow_le (s - 1)
    grind

/-! ## Group 4: `U4.3` (+ Rescued `U4.2(2)` & `int8_ef4` Matched-Pole `I1`) Proofs -/

private theorem discrete_strict_convex {f : Nat → Rat}
    (hconv : ∀ k, 2 * f (k + 1) < f k + f (k + 2))
    {a m b : Nat} (ham : a < m) (hmb : m < b) :
    ((b - a : Nat) : Rat) * f m <
      ((b - m : Nat) : Rat) * f a + ((m - a : Nat) : Rat) * f b := by
  let Δ : Nat → Rat := fun k => f (k + 1) - f k
  have hΔ_mono : ∀ {j k : Nat}, j < k → Δ j < Δ k := by
    intro j k hjk
    have hdiff : ∀ d : Nat, Δ j < Δ (j + (d + 1)) := by
      intro d
      induction d with
      | zero =>
          have h := hconv j; unfold Δ; grind
      | succ d' ih =>
          have h := hconv (j + (d' + 1)); unfold Δ at ih ⊢
          have hrew : j + (d' + 1) + 1 = j + (d' + 2) := by omega
          have hrew2 : j + (d' + 1) + 2 = j + (d' + 2) + 1 := by omega
          grind
    have hk : k = j + ((k - j - 1) + 1) := by omega
    rw [hk]; exact hdiff (k - j - 1)
  have hleft : ∀ d : Nat, 1 ≤ d →
      f (a + d) - f a ≤ (d : Rat) * Δ (a + d - 1) := by
    intro d hd
    induction d with
    | zero => omega
    | succ d' ih =>
        cases d' with
        | zero =>
            simp only [Nat.add_sub_cancel]
            unfold Δ; grind
        | succ d'' =>
            have hprev := ih (by omega)
            have hlt : Δ (a + (d'' + 1) - 1) < Δ (a + (d'' + 2) - 1) :=
              hΔ_mono (by omega)
            have hstep : f (a + (d'' + 2)) - f (a + (d'' + 1)) = Δ (a + (d'' + 2) - 1) := by
              unfold Δ
              have heq1 : a + (d'' + 2) - 1 = a + (d'' + 1) := by omega
              have heq2 : a + (d'' + 1) + 1 = a + (d'' + 2) := by omega
              rw [heq1, heq2]
            have hd_pos : (0 : Rat) ≤ ((d'' + 1 : Nat) : Rat) := Rat.natCast_nonneg
            have hmul : ((d'' + 1 : Nat) : Rat) * Δ (a + (d'' + 1) - 1) ≤
                ((d'' + 1 : Nat) : Rat) * Δ (a + (d'' + 2) - 1) := by
              have h1 : 0 ≤ ((d'' + 1 : Nat) : Rat) *
                  (Δ (a + (d'' + 2) - 1) - Δ (a + (d'' + 1) - 1)) :=
                Rat.mul_nonneg hd_pos (by grind)
              grind
            have hcast : ((d'' + 2 : Nat) : Rat) = ((d'' + 1 : Nat) : Rat) + 1 := by
              have h2 : d'' + 2 = (d'' + 1) + 1 := by omega
              rw [h2, Rat.natCast_add]; grind
            rw [hcast]; grind
  have hright : ∀ d : Nat, 1 ≤ d →
      (d : Rat) * Δ (m - 1) < f (m + d) - f m := by
    intro d hd
    induction d with
    | zero => omega
    | succ d' ih =>
        cases d' with
        | zero =>
            have hlt : Δ (m - 1) < Δ m := hΔ_mono (by omega)
            unfold Δ at hlt
            have hrew : m - 1 + 1 = m := by omega
            rw [hrew] at hlt
            grind
        | succ d'' =>
            have hprev := ih (by omega)
            have hlt : Δ (m - 1) < Δ (m + (d'' + 1)) := hΔ_mono (by omega)
            have hstep : f (m + (d'' + 2)) - f (m + (d'' + 1)) = Δ (m + (d'' + 1)) := by
              unfold Δ
              have heq : m + (d'' + 1) + 1 = m + (d'' + 2) := by omega
              rw [heq]
            have hcast : ((d'' + 2 : Nat) : Rat) = ((d'' + 1 : Nat) : Rat) + 1 := by
              have h2 : d'' + 2 = (d'' + 1) + 1 := by omega
              rw [h2, Rat.natCast_add]; grind
            rw [hcast]; grind
  have hL := hleft (m - a) (by omega)
  have hR := hright (b - m) (by omega)
  have hma_eq : a + (m - a) = m := by omega
  have hbm_eq : m + (b - m) = b := by omega
  rw [hma_eq] at hL
  rw [hbm_eq] at hR
  have hma_pos : (0 : Rat) < ((m - a : Nat) : Rat) := natCast_pos (by omega)
  have hbm_pos : (0 : Rat) < ((b - m : Nat) : Rat) := natCast_pos (by omega)
  have h1 : ((b - m : Nat) : Rat) * (f m - f a) ≤
      ((b - m : Nat) : Rat) * (((m - a : Nat) : Rat) * Δ (m - 1)) := by
    have hd : 0 ≤ ((b - m : Nat) : Rat) * (((m - a : Nat) : Rat) * Δ (m - 1) - (f m - f a)) :=
      Rat.mul_nonneg (by grind) (by grind)
    grind
  have h2 : ((m - a : Nat) : Rat) * (((b - m : Nat) : Rat) * Δ (m - 1)) <
      ((m - a : Nat) : Rat) * (f b - f m) := by
    have hd : 0 < ((m - a : Nat) : Rat) * ((f b - f m) - ((b - m : Nat) : Rat) * Δ (m - 1)) :=
      Rat.mul_pos hma_pos (by grind)
    grind
  have hsum_cast : ((b - a : Nat) : Rat) = ((b - m : Nat) : Rat) + ((m - a : Nat) : Rat) := by
    have hnat : b - a = (b - m) + (m - a) := by omega
    rw [hnat, Rat.natCast_add]
  rw [hsum_cast]; grind

theorem thm_u4_3_state_blind_mixed_rate_contamination
    (a m b : Nat) (ham : a < m) (hmb : m < b)
    (c g : Rat) (hc : 0 < c) (hg : rabs g < 1) :
    let α : Rat := ((m - a : Nat) : Rat) / ((b - a : Nat) : Rat)
    0 < α ∧ α < 1 ∧
    (1 - α) * (a : Rat) + α * (b : Rat) = (m : Rat) ∧
    rpow ((1 : Rat) / 2) m <
      (1 - α) * rpow ((1 : Rat) / 2) a + α * rpow ((1 : Rat) / 2) b ∧
    (c * rpow ((1 : Rat) / 2) m) / (1 - g * g) <
      ((1 - α) * (c * rpow ((1 : Rat) / 2) a) + α * (c * rpow ((1 : Rat) / 2) b)) /
        (1 - g * g) := by
  dsimp only
  let α : Rat := ((m - a : Nat) : Rat) / ((b - a : Nat) : Rat)
  have hba_pos : (0 : Rat) < ((b - a : Nat) : Rat) := natCast_pos (by omega)
  have hma_pos : (0 : Rat) < ((m - a : Nat) : Rat) := natCast_pos (by omega)
  have hbm_pos : (0 : Rat) < ((b - m : Nat) : Rat) := natCast_pos (by omega)
  have hba_ne : ((b - a : Nat) : Rat) ≠ 0 := by grind
  have hsum_cast : ((b - a : Nat) : Rat) = ((b - m : Nat) : Rat) + ((m - a : Nat) : Rat) := by
    have hnat : b - a = (b - m) + (m - a) := by omega
    rw [hnat, Rat.natCast_add]
  have h1mα : 1 - α = ((b - m : Nat) : Rat) / ((b - a : Nat) : Rat) := by
    unfold α
    symm
    apply (rat_div_eq_iff hba_ne).mpr
    have hmul : (((m - a : Nat) : Rat) / ((b - a : Nat) : Rat)) * ((b - a : Nat) : Rat) =
        ((m - a : Nat) : Rat) := rat_div_mul_cancel hba_ne
    grind
  have hconv : ∀ k : Nat, 2 * rpow ((1 : Rat) / 2) (k + 1) <
      rpow ((1 : Rat) / 2) k + rpow ((1 : Rat) / 2) (k + 2) := by
    intro k
    have hpos : 0 < rpow ((1 : Rat) / 2) k := rpow_pos (by grind) k
    change 2 * ((1 / 2) * rpow (1 / 2) k) <
      rpow (1 / 2) k + (1 / 2) * ((1 / 2) * rpow (1 / 2) k)
    grind
  have hstrict_int := discrete_strict_convex hconv ham hmb
  have hstrict : rpow ((1 : Rat) / 2) m <
      (1 - α) * rpow ((1 : Rat) / 2) a + α * rpow ((1 : Rat) / 2) b := by
    rw [h1mα]
    unfold α
    rw [rat_div_mul_assoc, rat_div_mul_assoc, rat_div_add_div_same]
    exact (rat_lt_div_iff hba_pos).mpr (by grind)
  have h1mg2 : 0 < 1 - g * g := by
    have hg2 : g * g < 1 := by
      rw [← rabs_sq g]
      have hnn := rabs_nonneg g
      have hd : 0 < (1 - rabs g) * (1 + rabs g) := Rat.mul_pos (by grind) (by grind)
      grind
    grind
  refine ⟨rat_div_pos hma_pos hba_pos, (rat_div_lt_iff hba_pos).mpr (by grind), ?_, hstrict, ?_⟩
  · have hmul : ((1 - α) * (a : Rat) + α * (b : Rat)) * ((b - a : Nat) : Rat) =
        (m : Rat) * ((b - a : Nat) : Rat) := by
      rw [h1mα]
      have h1 : (((b - m : Nat) : Rat) / ((b - a : Nat) : Rat)) * ((b - a : Nat) : Rat) =
          ((b - m : Nat) : Rat) := rat_div_mul_cancel hba_ne
      have h2 : α * ((b - a : Nat) : Rat) = ((m - a : Nat) : Rat) := rat_div_mul_cancel hba_ne
      have hbm_sub : ((b - m : Nat) : Rat) = (b : Rat) - (m : Rat) := by
        have h : (b - m) + m = b := by omega
        have hc' := congrArg (fun x : Nat => (x : Rat)) h
        rw [Rat.natCast_add] at hc'; grind
      have hma_sub : ((m - a : Nat) : Rat) = (m : Rat) - (a : Rat) := by
        have h : (m - a) + a = m := by omega
        have hc' := congrArg (fun x : Nat => (x : Rat)) h
        rw [Rat.natCast_add] at hc'; grind
      have hba_sub : ((b - a : Nat) : Rat) = (b : Rat) - (a : Rat) := by
        have h : (b - a) + a = b := by omega
        have hc' := congrArg (fun x : Nat => (x : Rat)) h
        rw [Rat.natCast_add] at hc'; grind
      grind
    have hc' := congrArg (fun z => z * ((b - a : Nat) : Rat)⁻¹) hmul
    simp only [Rat.mul_assoc, Rat.mul_inv_cancel ((b - a : Nat) : Rat) hba_ne, Rat.mul_one] at hc'
    exact hc'
  · apply rat_div_lt_div_of_lt h1mg2
    have hd : 0 < c * (((1 - α) * rpow ((1 : Rat) / 2) a + α * rpow ((1 : Rat) / 2) b) -
        rpow ((1 : Rat) / 2) m) := Rat.mul_pos hc (by grind)
    grind

theorem thm_u4_3_signed_ablation_vs_relu_halfspace_invariance
    {d : Nat} (u : Fin d → Rat) (α μ_fin μ_loop : Rat)
    (hu : normSq u = 1) (hα : 0 < α)
    (hfin : μ_fin < 0) (hloop : 0 < μ_loop) (hasym : μ_loop < -μ_fin) :
    (∀ h : Fin d → Rat, dot u (symAblate u α h) = (1 - α) * dot u h) ∧
    rabs (-α * μ_fin) / rabs (-α * μ_loop) = (-μ_fin) / μ_loop ∧
    1 < (-μ_fin) / μ_loop ∧
    (∀ h : Fin d → Rat, dot u h ≤ 0 →
      (∀ i, reluSteer u α h i = h i) ∧ distSq (reluSteer u α h) h = 0) ∧
    (∀ h : Fin d → Rat, 0 ≤ dot u h →
      (∀ i, reluSteer u α h i = symAblate u α h i) ∧
      dot u (reluSteer u α h) = (1 - α) * dot u h) := by
  have hsym : ∀ h : Fin d → Rat, dot u (symAblate u α h) = (1 - α) * dot u h := by
    intro h
    unfold symAblate dot
    dsimp only
    have h1 : sumFin (fun i => u i * (h i - α * (sumFin (fun j => u j * h j)) * u i)) =
        sumFin (fun i => u i * h i - (α * (sumFin (fun j => u j * h j))) * (u i * u i)) :=
      sumFin_congr (fun i => by grind)
    rw [h1, sumFin_sub, sumFin_mul_left]
    change dot u h - (α * dot u h) * normSq u = (1 - α) * dot u h
    rw [hu]; grind
  refine ⟨hsym, ?_, ?_, ?_, ?_⟩
  · have hr1 : rabs (-α * μ_fin) = α * (-μ_fin) := by
      have hp0 : 0 ≤ α * (-μ_fin) := Rat.mul_nonneg (by grind) (by grind)
      have hp : 0 ≤ -α * μ_fin := by grind
      unfold rabs; simp [hp]; grind
    have hr2 : rabs (-α * μ_loop) = α * μ_loop := by
      have hn : ¬ (0 ≤ -α * μ_loop) := by
        have hp : 0 < α * μ_loop := Rat.mul_pos hα hloop; grind
      unfold rabs; simp [hn]; grind
    rw [hr1, hr2]
    have hden_ne : α * μ_loop ≠ 0 := by have := Rat.mul_pos hα hloop; grind
    apply (rat_div_eq_iff hden_ne).mpr
    have hcancel : ((-μ_fin) / μ_loop) * μ_loop = -μ_fin := rat_div_mul_cancel (by grind)
    calc α * (-μ_fin) = α * (((-μ_fin) / μ_loop) * μ_loop) := by rw [hcancel]
      _ = ((-μ_fin) / μ_loop) * (α * μ_loop) := by grind
  · exact (rat_lt_div_iff hloop).mpr (by grind)
  · intro h hle
    have hmax : rmax 0 (dot u h) = 0 := by unfold rmax; split <;> grind
    have hpt : ∀ i, reluSteer u α h i = h i := by
      intro i; unfold reluSteer; rw [hmax]; grind
    refine ⟨hpt, ?_⟩
    unfold distSq normSq dot
    dsimp only
    rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun i => by rw [hpt i]; grind), sumFin_const_zero]
  · intro h hge
    have hmax : rmax 0 (dot u h) = dot u h := by unfold rmax; split <;> grind
    have hpt : ∀ i, reluSteer u α h i = symAblate u α h i := by
      intro i; unfold reluSteer symAblate; rw [hmax]
    refine ⟨hpt, ?_⟩
    have hdot_eq : dot u (reluSteer u α h) = dot u (symAblate u α h) :=
      sumFin_congr (fun i => by rw [hpt i])
    rw [hdot_eq, hsym h]

private theorem matVec_add {d : Nat} (M : Fin d → Fin d → Rat) (x y : Fin d → Rat) (i : Fin d) :
    matVec M (fun j => x j + y j) i = matVec M x i + matVec M y i := by
  unfold matVec dot
  rw [sumFin_congr (g := fun j => M i j * x j + M i j * y j) (fun j => by grind), sumFin_add]

private theorem matVec_scale {d : Nat} (M : Fin d → Fin d → Rat) (c : Rat) (x : Fin d → Rat) (i : Fin d) :
    matVec M (fun j => c * x j) i = c * matVec M x i := by
  unfold matVec dot
  rw [sumFin_congr (g := fun j => c * (M i j * x j)) (fun j => by grind), sumFin_mul_left]

private theorem normSq_sumFin_orth {d : Nat} : {R : Nat} →
    (δs : Fin R → Fin d → Rat) →
    (∀ j k : Fin R, j ≠ k → dot (δs j) (δs k) = 0) →
    normSq (fun i => sumFin (fun j => δs j i)) = sumFin (fun j => normSq (δs j))
  | 0, _, _ => by
      unfold normSq dot
      simp only [sumFin]
      rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun _ => by grind), sumFin_const_zero]
  | R + 1, δs, horth => by
      have ih := normSq_sumFin_orth (R := R) (fun j => δs j.succ)
        (fun j k hjk => horth j.succ k.succ (fun h => hjk (Fin.succ_inj.mp h)))
      have hsplit : (fun i => sumFin (fun j : Fin (R + 1) => δs j i)) =
          (fun i => δs 0 i + sumFin (fun j : Fin R => δs j.succ i)) := rfl
      rw [hsplit, normSq_add, ih]
      have hcross : dot (δs 0) (fun i => sumFin (fun j : Fin R => δs j.succ i)) = 0 := by
        unfold dot
        have h1 : sumFin (fun i => δs 0 i * sumFin (fun j : Fin R => δs j.succ i)) =
            sumFin (fun i => sumFin (fun j : Fin R => δs 0 i * δs j.succ i)) :=
          sumFin_congr (fun i => (sumFin_mul_left (δs 0 i) _).symm)
        rw [h1, sumFin_swap]
        have hzero : ∀ j : Fin R, sumFin (fun i => δs 0 i * δs j.succ i) = 0 :=
          fun j => horth 0 j.succ (Fin.succ_ne_zero j).symm
        rw [sumFin_congr hzero, sumFin_const_zero]
      rw [hcross]
      change normSq (δs 0) + 2 * 0 + sumFin (fun j => normSq (δs j.succ)) =
        normSq (δs 0) + sumFin (fun j => normSq (δs j.succ))
      grind

theorem thm_u4_3_coherent_tangent_drift_vs_orthogonal
    {d R : Nat} (W dW : Fin d → Fin d → Rat) (h0 δ : Fin d → Rat)
    (δs : Fin R → Fin d → Rat)
    (hWh0 : ∀ i, matVec W h0 i = 0)
    (hWδ : ∀ i, matVec W δ i = 0)
    (hdWh0 : ∀ i, matVec dW h0 i = δ i)
    (hdWδ : ∀ i, matVec dW δ i = 0)
    (h_eq_norm : ∀ j : Fin R, normSq (δs j) = normSq δ)
    (h_orth : ∀ j k : Fin R, j ≠ k → dot (δs j) (δs k) = 0) :
    (∀ r : Nat, normSq (fun i => cohLoopStep W δ h0 r i - h0 i) =
      (r : Rat) * (r : Rat) * normSq δ) ∧
    (∀ r : Nat, normSq (fun i => multLoopStep W dW h0 r i - h0 i) =
      (r : Rat) * (r : Rat) * normSq δ) ∧
    normSq (fun i => sumFin (fun j => δs j i)) = (R : Rat) * normSq δ ∧
    (2 ≤ R → 0 < normSq δ →
      normSq (fun i => sumFin (fun j => δs j i)) <
        (R : Rat) * (R : Rat) * normSq δ) := by
  have hcoh_closed : ∀ r i, cohLoopStep W δ h0 r i = h0 i + (r : Rat) * δ i := by
    intro r
    induction r with
    | zero => intro i; simp [cohLoopStep]; grind
    | succ k ih =>
        intro i
        simp only [cohLoopStep]
        have hprev : cohLoopStep W δ h0 k = fun j => h0 j + (k : Rat) * δ j := funext ih
        rw [hprev, matVec_add, matVec_scale, hWh0 i, hWδ i]
        have hcast : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := by rw [Rat.natCast_add]; grind
        rw [hcast]; grind
  have hmult_closed : ∀ r i, multLoopStep W dW h0 r i = h0 i + (r : Rat) * δ i := by
    intro r
    induction r with
    | zero => intro i; simp [multLoopStep]; grind
    | succ k ih =>
        intro i
        simp only [multLoopStep]
        have hprev : multLoopStep W dW h0 k = fun j => h0 j + (k : Rat) * δ j := funext ih
        rw [hprev, matVec_add, matVec_scale, hWh0 i, hWδ i,
          matVec_add, matVec_scale, hdWh0 i, hdWδ i]
        have hcast : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := by rw [Rat.natCast_add]; grind
        rw [hcast]; grind
  have horth_sum : normSq (fun i => sumFin (fun j => δs j i)) = (R : Rat) * normSq δ := by
    rw [normSq_sumFin_orth δs h_orth, sumFin_congr h_eq_norm, sumFin_const]
  refine ⟨?_, ?_, horth_sum, ?_⟩
  · intro r
    have heq : (fun i => cohLoopStep W δ h0 r i - h0 i) = (fun i => (r : Rat) * δ i) :=
      funext (fun i => by rw [hcoh_closed r i]; grind)
    rw [heq, normSq_scale]
  · intro r
    have heq : (fun i => multLoopStep W dW h0 r i - h0 i) = (fun i => (r : Rat) * δ i) :=
      funext (fun i => by rw [hmult_closed r i]; grind)
    rw [heq, normSq_scale]
  · intro hR hδ
    rw [horth_sum]
    have hR2 : (2 : Rat) ≤ (R : Rat) := Rat.natCast_le_natCast.mpr hR
    have hd : 0 < ((R : Rat) * ((R : Rat) - 1)) * normSq δ :=
      Rat.mul_pos (Rat.mul_pos (by grind) (by grind)) hδ
    grind

theorem thm_u4_3_negctrl_r10bis_oscillation_bounded :
    ∀ r : Nat,
      distSq (multLoopStep zeroMat2 negTwoId2 e0Vec2 r) e0Vec2 =
        (if r % 2 = 0 then 0 else 4) ∧
      distSq (multLoopStep zeroMat2 negTwoId2 e0Vec2 r) e0Vec2 ≤ 4 := by
  have hstep : ∀ r i, multLoopStep zeroMat2 negTwoId2 e0Vec2 r i =
      if r % 2 = 0 then e0Vec2 i else -e0Vec2 i := by
    intro r
    induction r with
    | zero => intro i; simp [multLoopStep]
    | succ k ih =>
        intro i
        simp only [multLoopStep]
        have hzero : matVec zeroMat2 (multLoopStep zeroMat2 negTwoId2 e0Vec2 k) i = 0 := by
          unfold matVec dot zeroMat2; simp [sumFin]; grind
        have hneg2 : matVec negTwoId2 (multLoopStep zeroMat2 negTwoId2 e0Vec2 k) i =
            -2 * multLoopStep zeroMat2 negTwoId2 e0Vec2 k i := by
          unfold matVec dot negTwoId2
          let v := multLoopStep zeroMat2 negTwoId2 e0Vec2 k
          change sumFin (fun j : Fin 2 => (if i = j then (-2 : Rat) else 0) * v j) = -2 * v i
          have h01 : (0 : Fin 2) ≠ (Fin.succ (0 : Fin 1)) := (Fin.succ_ne_zero _).symm
          have h10 : (Fin.succ (0 : Fin 1)) ≠ (0 : Fin 2) := Fin.succ_ne_zero _
          cases i using Fin.cases with
          | zero =>
              change (if (0 : Fin 2) = 0 then (-2 : Rat) else 0) * v 0 +
                ((if (0 : Fin 2) = Fin.succ 0 then (-2 : Rat) else 0) * v (Fin.succ 0) + 0) = -2 * v 0
              simp only [↓reduceIte, h01]; grind
          | succ j =>
              cases j using Fin.cases with
              | zero =>
                  change (if (Fin.succ (0 : Fin 1)) = 0 then (-2 : Rat) else 0) * v 0 +
                    ((if (Fin.succ (0 : Fin 1)) = Fin.succ 0 then (-2 : Rat) else 0) * v (Fin.succ 0) + 0) =
                    -2 * v (Fin.succ 0)
                  simp only [↓reduceIte, h10]; grind
              | succ j' => exact Fin.elim0 j'
        rw [hzero, hneg2, ih i]
        by_cases hk : k % 2 = 0
        · have hk1 : ¬ ((k + 1) % 2 = 0) := by omega
          simp [hk, hk1]; grind
        · have hk1 : (k + 1) % 2 = 0 := by omega
          simp [hk, hk1]; grind
  intro r
  have hval : distSq (multLoopStep zeroMat2 negTwoId2 e0Vec2 r) e0Vec2 =
      if r % 2 = 0 then 0 else 4 := by
    unfold distSq normSq dot
    dsimp only
    rw [sumFin_congr (g := fun i => (if r % 2 = 0 then (0 : Rat) else -2 * e0Vec2 i) *
        (if r % 2 = 0 then (0 : Rat) else -2 * e0Vec2 i))
      (fun i => by rw [hstep r i]; by_cases h : r % 2 = 0 <;> (simp [h]; grind))]
    by_cases h : r % 2 = 0
    · simp only [h, ↓reduceIte]
      rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun _ => by grind), sumFin_const_zero]
    · simp only [h, ↓reduceIte]
      change (-2 * e0Vec2 0) * (-2 * e0Vec2 0) + ((-2 * e0Vec2 1) * (-2 * e0Vec2 1) + 0) = 4
      unfold e0Vec2
      have h0v : (0 : Fin 2).val = 0 := rfl
      have h1v : (1 : Fin 2).val = 1 := rfl
      rw [h0v, h1v]
      grind
  refine ⟨hval, ?_⟩
  rw [hval]; split <;> grind

theorem thm_u4_3_matrix_diag_scaling_ceiling_and_r10ter_negctrl
    {d : Nat} (hd : 1 ≤ d)
    (W_hat : Fin d → Fin d → Rat)
    (E : Fin d → Fin d → Fin d → Rat)
    (R : Fin d → Rat)
    (hW : ∀ i, 0 < normSq (W_hat i))
    (hiso : ∀ i j l : Fin d,
      sumFin (fun k => E k i j * E k i l) = if j = l then R i else 0) :
    (∀ s : Fin d → Fin d → Rat,
      (((d - 1 : Nat) : Rat) / (d : Rat)) * sumFin (fun k => frobNormSq (E k)) ≤
        sumFin (fun k => frobNormSq (fun i j => (W_hat i j + E k i j) - s k i * W_hat i j))) ∧
    (sumFin (fun k => frobNormSq (fun i j =>
        (W_hat i j + E k i j) -
          (1 + dot (E k i) (W_hat i) / normSq (W_hat i)) * W_hat i j)) =
      (((d - 1 : Nat) : Rat) / (d : Rat)) * sumFin (fun k => frobNormSq (E k))) ∧
    (∀ y y_hat : Fin d → Rat, (∀ i, y_hat i ≠ 0) →
      distSq (fun i => (y i / y_hat i) * y_hat i) y = 0) := by
  have hd_pos : (0 : Rat) < (d : Rat) := natCast_pos (by omega)
  have hd_ne : (d : Rat) ≠ 0 := by grind
  have hd_sub : ((d - 1 : Nat) : Rat) = (d : Rat) - 1 := by
    have hnat : (d - 1) + 1 = d := by omega
    have hc := congrArg (fun x : Nat => (x : Rat)) hnat
    rw [Rat.natCast_add] at hc; grind
  -- Per-row isotropic energy: `∑_k ‖E_{k,i}‖² = d * R_i`.
  have hrow_energy : ∀ i : Fin d, sumFin (fun k => normSq (E k i)) = (d : Rat) * R i := by
    intro i
    unfold normSq dot
    rw [sumFin_swap]
    rw [sumFin_congr (g := fun _ => R i) (fun j => by simpa using hiso i j j), sumFin_const]
  -- Per-row isotropic projection sum: `∑_k (E_{k,i} · v)² = R_i * ‖v‖²`.
  have hrow_proj : ∀ (i : Fin d) (v : Fin d → Rat),
      sumFin (fun k => dot (E k i) v * dot (E k i) v) = R i * normSq v := by
    intro i v
    have hexp : ∀ k : Fin d,
        dot (E k i) v * dot (E k i) v =
          sumFin (fun j => sumFin (fun l => (E k i j * E k i l) * (v j * v l))) := by
      intro k
      unfold dot
      rw [← sumFin_mul_right]
      apply sumFin_congr
      intro j
      rw [← sumFin_mul_left (E k i j * v j)]
      exact sumFin_congr (fun l => by grind)
    rw [sumFin_congr hexp, sumFin_swap]
    have hinner : ∀ j : Fin d,
        sumFin (fun k => sumFin (fun l => (E k i j * E k i l) * (v j * v l))) =
          R i * (v j * v j) := by
      intro j
      rw [sumFin_swap]
      have h2 : sumFin (fun l => sumFin (fun k => (E k i j * E k i l) * (v j * v l))) =
          sumFin (fun l => if l = j then R i * (v j * v j) else 0) := by
        apply sumFin_congr
        intro l
        rw [sumFin_mul_right, hiso i j l]
        by_cases hlj : l = j
        · subst hlj; simp
        · have hjl : j ≠ l := fun h => hlj h.symm
          simp [hlj, hjl]
      rw [h2, sumFin_single]
    rw [sumFin_congr hinner, sumFin_mul_left]
    rfl
  -- Total residual Frobenius energy `∑_k ‖E_k‖_F² = d * ∑_i R_i`.
  have htot_energy : sumFin (fun k => frobNormSq (E k)) = (d : Rat) * sumFin R := by
    unfold frobNormSq
    rw [sumFin_swap, sumFin_congr hrow_energy, sumFin_mul_left]
  -- Exact sum of optimal per-row residuals across `(k, i)`.
  have hopt_sum :
      sumFin (fun k => sumFin (fun i =>
        normSq (E k i) - (dot (E k i) (W_hat i) * dot (E k i) (W_hat i)) / normSq (W_hat i))) =
      (((d - 1 : Nat) : Rat) / (d : Rat)) * sumFin (fun k => frobNormSq (E k)) := by
    rw [sumFin_swap]
    have hrow_opt : ∀ i : Fin d,
        sumFin (fun k => normSq (E k i) -
          (dot (E k i) (W_hat i) * dot (E k i) (W_hat i)) / normSq (W_hat i)) =
        ((d - 1 : Nat) : Rat) * R i := by
      intro i
      rw [sumFin_sub, hrow_energy i, sumFin_div_right, hrow_proj i (W_hat i)]
      have hWne : normSq (W_hat i) ≠ 0 := by have := hW i; grind
      have hcancel : (R i * normSq (W_hat i)) / normSq (W_hat i) = R i :=
        (rat_div_eq_iff hWne).mpr rfl
      rw [hcancel, hd_sub]; grind
    rw [sumFin_congr hrow_opt, sumFin_mul_left, htot_energy]
    have hcancel : (((d - 1 : Nat) : Rat) / (d : Rat)) * (d : Rat) = ((d - 1 : Nat) : Rat) :=
      rat_div_mul_cancel hd_ne
    calc ((d - 1 : Nat) : Rat) * sumFin R
        = ((((d - 1 : Nat) : Rat) / (d : Rat)) * (d : Rat)) * sumFin R := by rw [hcancel]
      _ = (((d - 1 : Nat) : Rat) / (d : Rat)) * ((d : Rat) * sumFin R) := by grind
  -- Row-wise quadratic identity for arbitrary scale `s k i`.
  have hrow_quad : ∀ (k i : Fin d) (sc : Rat),
      normSq (fun j => (W_hat i j + E k i j) - sc * W_hat i j) =
        normSq (W_hat i) * ((sc - 1) * (sc - 1)) -
          2 * dot (E k i) (W_hat i) * (sc - 1) + normSq (E k i) := by
    intro k i sc
    have hpt : (fun j => (W_hat i j + E k i j) - sc * W_hat i j) =
        (fun j => E k i j - (sc - 1) * W_hat i j) :=
      funext (fun j => by grind)
    rw [hpt, normSq_sub, normSq_scale, dot_comm (E k i), dot_scale_left, dot_comm (W_hat i)]
    grind
  refine ⟨?_, ?_, ?_⟩
  · intro s
    rw [← hopt_sum]
    unfold frobNormSq
    apply sumFin_le_sumFin
    intro k
    apply sumFin_le_sumFin
    intro i
    rw [hrow_quad k i (s k i)]
    exact quad_vertex_min (normSq (W_hat i)) (dot (E k i) (W_hat i)) (normSq (E k i))
      (s k i - 1) (hW i)
  · rw [← hopt_sum]
    unfold frobNormSq
    apply sumFin_congr
    intro k
    apply sumFin_congr
    intro i
    rw [hrow_quad k i (1 + dot (E k i) (W_hat i) / normSq (W_hat i))]
    have hsub : (1 + dot (E k i) (W_hat i) / normSq (W_hat i)) - 1 =
        dot (E k i) (W_hat i) / normSq (W_hat i) := by grind
    rw [hsub]
    exact quad_vertex_attained (normSq (W_hat i)) (dot (E k i) (W_hat i)) (normSq (E k i))
      (by have := hW i; grind)
  · intro y y_hat hyhat
    unfold distSq normSq dot
    dsimp only
    rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun i => by
      rw [rat_div_mul_cancel (hyhat i)]; grind), sumFin_const_zero]

theorem thm_u4_2p2_cf_needle_erasure_single_step
    (x1 x2 q_max : Rat) (hx1 : x1 ≠ 0) (hx2 : x2 ≠ 0) (hq : 0 < q_max)
    (hcf : 2 * q_max ≤ rabs x2 / rabs x1) :
    qRoundEven (x1 / (rabs x2 / q_max)) = 0 ∧
    qRoundEven ((1 : Rat) / ((14 : Rat) / 7)) = 0 ∧
    qRoundEven ((1 : Rat) / ((13 : Rat) / 7)) = 1 := by
  have hx1_pos : 0 < rabs x1 := by unfold rabs; split <;> grind
  have hx2_pos : 0 < rabs x2 := by unfold rabs; split <;> grind
  have hs_pos : 0 < rabs x2 / q_max := rat_div_pos hx2_pos hq
  have hle_half : rabs (x1 / (rabs x2 / q_max)) ≤ (1 : Rat) / 2 := by
    rw [rabs_div_pos hs_pos, rat_div_le_iff hs_pos]
    have h1 := (rat_le_div_iff hx1_pos).mp hcf
    have h2 : (2 * q_max * rabs x1) / q_max = 2 * rabs x1 := by
      apply (rat_div_eq_iff (by grind)).mpr; grind
    have h3 := rat_div_le_div_of_le hq h1
    rw [h2] at h3
    grind
  refine ⟨qRoundEven_eq_zero_of_rabs_le_half hle_half, ?_, ?_⟩
  · have heq : (1 : Rat) / ((14 : Rat) / 7) = (1 : Rat) / 2 := by grind
    rw [heq]; exact qRoundEven_half
  · have heq : (1 : Rat) / ((13 : Rat) / 7) = (7 : Rat) / 13 := by grind
    rw [heq]
    unfold qRoundEven
    dsimp only
    rw [rat_floor_eq_of_bounds (k := 0) (by grind) (by grind)]
    have h1 : ¬ ((7 : Rat) / 13 - ((0 : Int) : Rat) < (1 : Rat) / 2) := by grind
    have h2 : (1 : Rat) / 2 < (7 : Rat) / 13 - ((0 : Int) : Rat) := by grind
    simp only [h1, h2, ↓reduceIte]
    rfl

theorem thm_u4_3_int8_ef4_matched_pole_identities
    (g γ : Rat) (hg : rabs g < 1) :
    efModelIIVarGain g γ = 1 + ((g - γ) * (g - γ)) / (1 - g * g) ∧
    1 ≤ efModelIIVarGain g γ ∧
    (efModelIIVarGain g γ = 1 ↔ γ = g) ∧
    efModelIVarGain g γ = 1 + (g * g * (1 - γ) * (1 - γ)) / (1 - g * g) ∧
    1 ≤ efModelIVarGain g γ ∧
    (efModelIVarGain g γ = 1 ↔ (g = 0 ∨ γ = 1)) ∧
    efModelIIVarGain 0 ((19 : Rat) / 20) = (761 : Rat) / 400 ∧
    efModelIIVarGain ((19 : Rat) / 20) ((19 : Rat) / 20) = 1 ∧
    efModelIIVarGain ((19 : Rat) / 20) ((19 : Rat) / 20) <
      efModelIIVarGain 0 ((19 : Rat) / 20) := by
  have h1mg2 : 0 < 1 - g * g := by
    have hg2 : g * g < 1 := by
      rw [← rabs_sq g]
      have hnn := rabs_nonneg g
      have hd : 0 < (1 - rabs g) * (1 + rabs g) := Rat.mul_pos (by grind) (by grind)
      grind
    grind
  have hden_ne : 1 - g * g ≠ 0 := by grind
  have hid2 : efModelIIVarGain g γ = 1 + ((g - γ) * (g - γ)) / (1 - g * g) := by
    unfold efModelIIVarGain
    apply (rat_div_eq_iff hden_ne).mpr
    have hcancel : (((g - γ) * (g - γ)) / (1 - g * g)) * (1 - g * g) = (g - γ) * (g - γ) :=
      rat_div_mul_cancel hden_ne
    grind
  have hid1 : efModelIVarGain g γ = 1 + (g * g * (1 - γ) * (1 - γ)) / (1 - g * g) := by
    unfold efModelIVarGain
    apply (rat_div_eq_iff hden_ne).mpr
    have hcancel : ((g * g * (1 - γ) * (1 - γ)) / (1 - g * g)) * (1 - g * g) =
        g * g * (1 - γ) * (1 - γ) := rat_div_mul_cancel hden_ne
    grind
  refine ⟨hid2, ?_, ?_, hid1, ?_, ?_,
    by unfold efModelIIVarGain; grind,
    by unfold efModelIIVarGain; grind,
    by unfold efModelIIVarGain; grind⟩
  · rw [hid2]
    have hnn := rat_div_nonneg (sq_nonneg (g - γ)) h1mg2
    grind
  · rw [hid2]
    constructor
    · intro h
      have h0 : ((g - γ) * (g - γ)) / (1 - g * g) = 0 := by grind
      have hsq0 : (g - γ) * (g - γ) = 0 := by
        have hm := (rat_div_eq_iff hden_ne).mp h0; grind
      by_cases heq : γ = g
      · exact heq
      · exfalso
        have hp := sq_pos_of_ne_zero (x := g - γ) (by grind)
        grind
    · intro h; subst h; grind
  · rw [hid1]
    have hnn : 0 ≤ g * g * (1 - γ) * (1 - γ) := by
      have h := Rat.mul_nonneg (sq_nonneg g) (sq_nonneg (1 - γ))
      grind
    have hd := rat_div_nonneg hnn h1mg2
    grind
  · rw [hid1]
    constructor
    · intro h
      have h0 : (g * g * (1 - γ) * (1 - γ)) / (1 - g * g) = 0 := by grind
      have hsq0 : (g * (1 - γ)) * (g * (1 - γ)) = 0 := by
        have hm := (rat_div_eq_iff hden_ne).mp h0; grind
      by_cases hg0 : g = 0
      · exact Or.inl hg0
      · right
        by_cases hγ1 : γ = 1
        · exact hγ1
        · exfalso
          have hp := Rat.mul_pos (sq_pos_of_ne_zero hg0) (sq_pos_of_ne_zero (x := 1 - γ) (by grind))
          grind
    · intro h
      rcases h with rfl | rfl <;> grind

/-! ## Group 5: `U5.4` Proofs -/

theorem thm_u5_4_weak_judge_fpr_and_voting_iff
    {m : Nat} (p : Fin m → Rat) (hp : IsProbDist p)
    (Y S W : Fin m → Nat) :
    let e_S := probEvent p (fun i => decide (S i ≠ Y i))
    let e_W := probEvent p (fun i => decide (W i ≠ Y i))
    let jointFPR := probEvent p (fun i => decide (S i ≠ W i ∧ S i = Y i))
    let pAcc := probEvent p (fun i => decide (S i = Y i))
    let pAgr := probEvent p (fun i => decide (S i = W i))
    let pBoth := probEvent p (fun i => decide (S i = Y i ∧ S i = W i))
    let pWrongAgr := probEvent p (fun i => decide (S i ≠ Y i ∧ S i = W i))
    e_W - e_S ≤ jointFPR ∧
    (e_S < 1 → (e_W - e_S) / (1 - e_S) ≤ jointFPR / (1 - e_S)) ∧
    (0 < pAgr → 0 < pAcc → pAcc < 1 →
      (pBoth / pAgr < pAcc ↔ pBoth / pAcc < pWrongAgr / (1 - pAcc))) := by
  dsimp only
  have hfpr : probEvent p (fun i => decide (W i ≠ Y i)) -
      probEvent p (fun i => decide (S i ≠ Y i)) ≤
      probEvent p (fun i => decide (S i ≠ W i ∧ S i = Y i)) := by
    have hsum : probEvent p (fun i => decide (W i ≠ Y i)) ≤
        probEvent p (fun i => decide (S i ≠ W i ∧ S i = Y i)) +
          probEvent p (fun i => decide (S i ≠ Y i)) := by
      unfold probEvent
      rw [← sumFin_add]
      apply sumFin_le_sumFin
      intro i
      have hpi := hp.nonneg i
      by_cases hWY : W i = Y i <;> by_cases hSY : S i = Y i
      · simp [hWY, hSY]; grind
      · simp [hWY, hSY]; grind
      · have hSW : S i ≠ W i := fun h => hWY (h.symm.trans hSY)
        simp [hWY, hSY]; grind
      · simp [hWY, hSY]; grind
    grind
  have hagr_split :
      probEvent p (fun i => decide (S i = W i)) =
        probEvent p (fun i => decide (S i = Y i ∧ S i = W i)) +
          probEvent p (fun i => decide (S i ≠ Y i ∧ S i = W i)) := by
    unfold probEvent
    rw [← sumFin_add]
    apply sumFin_congr
    intro i
    by_cases hSY : S i = Y i <;> by_cases hSW : S i = W i <;> (simp [hSY, hSW]; try grind)
  refine ⟨hfpr, ?_, ?_⟩
  · intro heS1
    exact rat_div_le_div_of_le (by grind) hfpr
  · intro hAgr hAcc0 hAcc1
    have h1mAcc : 0 < 1 - probEvent p (fun i => decide (S i = Y i)) := by grind
    rw [rat_div_lt_iff hAgr, rat_div_lt_div_iff hAcc0 h1mAcc]
    rw [hagr_split]
    grind

private theorem calm_witness_core (q : Nat) (hq : 2 ≤ q) :
    IsProbDist (calmWitnessProb q) ∧
    (∀ i : Fin q, 0 < calmWitnessConf q i ∧ calmWitnessConf q i < 1) ∧
    binnedECE (calmWitnessProb q)
      (fun i => decide (calmWitnessCan q i = calmWitnessY q i))
      (calmWitnessConf q) (calmWitnessBin q) = 0 ∧
    calmExcess (calmWitnessProb q) (calmWitnessCan q) (calmWitnessCan q) (calmWitnessPert q) =
      1 - (1 : Rat) / (q : Rat) ∧
    calmCorruptionRate (calmWitnessProb q) (calmWitnessY q) (calmWitnessCan q) (calmWitnessPert q) -
      calmRecoveryRate (calmWitnessProb q) (calmWitnessY q) (calmWitnessCan q) (calmWitnessPert q) =
      1 - (1 : Rat) / (q : Rat) := by
  have hq_pos : (0 : Rat) < (q : Rat) := natCast_pos (by omega)
  have hq_ne : (q : Rat) ≠ 0 := by grind
  have hq_sub : ((q - 1 : Nat) : Rat) = (q : Rat) - 1 := by
    have hnat : (q - 1) + 1 = q := by omega
    have hc := congrArg (fun x : Nat => (x : Rat)) hnat
    rw [Rat.natCast_add] at hc; grind
  let hq0 : Fin q := ⟨0, by omega⟩
  have hprob : IsProbDist (calmWitnessProb q) := by
    constructor
    · intro _; unfold calmWitnessProb; exact rat_div_nonneg (by grind) hq_pos
    · unfold calmWitnessProb
      rw [sumFin_const, rat_mul_div_cancel hq_ne]
  have hzero_mass : sumFin (fun i : Fin q => if i.val = 0 then (1 : Rat) / (q : Rat) else 0) =
      (1 : Rat) / (q : Rat) := by
    have h1 : sumFin (fun i : Fin q => if i.val = 0 then (1 : Rat) / (q : Rat) else 0) =
        sumFin (fun i : Fin q => if i = hq0 then (1 : Rat) / (q : Rat) else 0) := by
      apply sumFin_congr
      intro i
      have hiff : i.val = 0 ↔ i = hq0 := by
        constructor
        · intro h; exact Fin.ext h
        · intro h; rw [h]
      by_cases hi : i = hq0
      · have h1 : i.val = 0 := hiff.mpr hi
        calc (if i.val = 0 then (1 : Rat) / (q : Rat) else 0) = (1 : Rat) / (q : Rat) := by simp [h1]
          _ = (if i = hq0 then (1 : Rat) / (q : Rat) else 0) := by simp [hi]
      · have hne : i.val ≠ 0 := fun h => hi (hiff.mp h)
        calc (if i.val = 0 then (1 : Rat) / (q : Rat) else 0) = 0 := by simp [hne]
          _ = (if i = hq0 then (1 : Rat) / (q : Rat) else 0) := by simp [hi]
    rw [h1, sumFin_single]
  have hnonzero_mass : sumFin (fun i : Fin q => if i.val ≠ 0 then (1 : Rat) / (q : Rat) else 0) =
      1 - (1 : Rat) / (q : Rat) := by
    have hadd : sumFin (fun i : Fin q => if i.val ≠ 0 then (1 : Rat) / (q : Rat) else 0) +
        sumFin (fun i : Fin q => if i.val = 0 then (1 : Rat) / (q : Rat) else 0) = 1 := by
      rw [← sumFin_add]
      have hc : sumFin (fun i : Fin q =>
          (if i.val ≠ 0 then (1 : Rat) / (q : Rat) else 0) +
          (if i.val = 0 then (1 : Rat) / (q : Rat) else 0)) =
          sumFin (calmWitnessProb q) := by
        apply sumFin_congr
        intro i
        unfold calmWitnessProb
        by_cases h0 : i.val = 0 <;> (simp [h0]; grind)
      rw [hc, hprob.sum_eq_one]
    rw [hzero_mass] at hadd; grind
  refine ⟨hprob, ?_, ?_, ?_, ?_⟩
  · intro _
    unfold calmWitnessConf
    rw [hq_sub]
    have hq2 : (2 : Rat) ≤ (q : Rat) := Rat.natCast_le_natCast.mpr hq
    exact ⟨rat_div_pos (by grind) hq_pos, (rat_div_lt_iff hq_pos).mpr (by grind)⟩
  · unfold binnedECE calmWitnessProb calmWitnessCan calmWitnessY calmWitnessConf calmWitnessBin
    simp only [sumFin]
    have hbin0 : ∀ i : Fin q, (⟨0, Nat.zero_lt_one⟩ : Fin 1) = (0 : Fin 1) := fun _ => rfl
    have hinner : sumFin (fun i : Fin q =>
        if (⟨0, Nat.zero_lt_one⟩ : Fin 1) = (0 : Fin 1) then
          (1 : Rat) / (q : Rat) *
            ((if decide (true = decide (i.val ≠ 0)) then (1 : Rat) else 0) -
              ((q - 1 : Nat) : Rat) / (q : Rat))
        else 0) = 0 := by
      have h1 : sumFin (fun i : Fin q =>
          if (⟨0, Nat.zero_lt_one⟩ : Fin 1) = (0 : Fin 1) then
            (1 : Rat) / (q : Rat) *
              ((if decide (true = decide (i.val ≠ 0)) then (1 : Rat) else 0) -
                ((q - 1 : Nat) : Rat) / (q : Rat))
          else 0) =
          sumFin (fun i : Fin q => if i.val ≠ 0 then (1 : Rat) / (q : Rat) else 0) -
            sumFin (fun _ : Fin q => ((1 : Rat) / (q : Rat)) * (((q - 1 : Nat) : Rat) / (q : Rat))) := by
        rw [← sumFin_sub]
        apply sumFin_congr
        intro i
        simp only [hbin0 i, ↓reduceIte]
        by_cases h0 : i.val = 0 <;> simp [h0] <;> grind
      rw [h1, hnonzero_mass, sumFin_const, hq_sub]
      have hcancel : (q : Rat) * ((1 : Rat) / (q : Rat)) = 1 := rat_mul_div_cancel hq_ne
      have hprod : (q : Rat) * (((1 : Rat) / (q : Rat)) * (((q : Rat) - 1) / (q : Rat))) =
          ((q : Rat) - 1) / (q : Rat) := by
        calc (q : Rat) * (((1 : Rat) / (q : Rat)) * (((q : Rat) - 1) / (q : Rat)))
            = ((q : Rat) * ((1 : Rat) / (q : Rat))) * (((q : Rat) - 1) / (q : Rat)) := by grind
          _ = ((q : Rat) - 1) / (q : Rat) := by rw [hcancel]; grind
      rw [hprod]
      have hqdiv : (q : Rat) / (q : Rat) = 1 := (rat_div_eq_iff hq_ne).mpr (by grind)
      rw [← rat_div_sub_div_same, hqdiv]; grind
    rw [hinner]
    unfold rabs; grind
  · unfold calmExcess calmCR calmRR probEvent calmWitnessProb calmWitnessCan calmWitnessPert
    have hcr : sumFin (fun _ : Fin q => (1 : Rat) / (q : Rat)) = 1 := hprob.sum_eq_one
    have hrr : sumFin (fun i : Fin q => if decide (decide (i.val = 0) = true) then (1 : Rat) / (q : Rat) else 0) =
        (1 : Rat) / (q : Rat) := by
      rw [sumFin_congr (g := fun i : Fin q => if i.val = 0 then (1 : Rat) / (q : Rat) else 0)
        (fun i => by by_cases h0 : i.val = 0 <;> simp [h0]), hzero_mass]
    simp only [decide_true, ↓reduceIte]
    rw [hcr, hrr]
  · unfold calmCorruptionRate calmRecoveryRate probEvent calmWitnessProb calmWitnessY calmWitnessCan calmWitnessPert
    have hcorr : sumFin (fun i : Fin q =>
        if decide (true = decide (i.val ≠ 0) ∧ decide (i.val = 0) ≠ decide (i.val ≠ 0))
        then (1 : Rat) / (q : Rat) else 0) = 1 - (1 : Rat) / (q : Rat) := by
      rw [sumFin_congr (g := fun i : Fin q => if i.val ≠ 0 then (1 : Rat) / (q : Rat) else 0)
        (fun i => by by_cases h0 : i.val = 0 <;> simp [h0]), hnonzero_mass]
    have hrec : sumFin (fun i : Fin q =>
        if decide (true ≠ decide (i.val ≠ 0) ∧ decide (i.val = 0) = decide (i.val ≠ 0))
        then (1 : Rat) / (q : Rat) else 0) = 0 := by
      rw [sumFin_congr (g := fun _ => (0 : Rat))
        (fun i => by by_cases h0 : i.val = 0 <;> simp [h0]), sumFin_const_zero]
    rw [hcorr, hrec]; grind

theorem thm_u5_4_ece_zero_vs_calm_excess_q_family
    (q : Nat) (hq : 2 ≤ q) :
    IsProbDist (calmWitnessProb q) ∧
    (∀ i : Fin q, 0 < calmWitnessConf q i ∧ calmWitnessConf q i < 1) ∧
    binnedECE (calmWitnessProb q)
      (fun i => decide (calmWitnessCan q i = calmWitnessY q i))
      (calmWitnessConf q) (calmWitnessBin q) = 0 ∧
    calmExcess (calmWitnessProb q) (calmWitnessCan q) (calmWitnessCan q) (calmWitnessPert q) =
      1 - (1 : Rat) / (q : Rat) ∧
    calmCorruptionRate (calmWitnessProb q) (calmWitnessY q) (calmWitnessCan q) (calmWitnessPert q) -
      calmRecoveryRate (calmWitnessProb q) (calmWitnessY q) (calmWitnessCan q) (calmWitnessPert q) =
      1 - (1 : Rat) / (q : Rat) ∧
    (∀ ε : Rat, 0 < ε → ∃ q' : Nat, 2 ≤ q' ∧
      binnedECE (calmWitnessProb q')
        (fun i => decide (calmWitnessCan q' i = calmWitnessY q' i))
        (calmWitnessConf q') (calmWitnessBin q') = 0 ∧
      1 - ε < calmExcess (calmWitnessProb q')
        (calmWitnessCan q') (calmWitnessCan q') (calmWitnessPert q')) := by
  obtain ⟨hprob, hconf, hece, hexcess, hcorr⟩ := calm_witness_core q hq
  refine ⟨hprob, hconf, hece, hexcess, hcorr, ?_⟩
  intro ε hε
  obtain ⟨n, hn⟩ := rat_archimedean_nat ((1 : Rat) / ε)
  obtain ⟨_, _, hece', hexcess', _⟩ := calm_witness_core (n + 2) (by omega)
  refine ⟨n + 2, by omega, hece', ?_⟩
  rw [hexcess']
  have hn2_pos : (0 : Rat) < ((n + 2 : Nat) : Rat) := natCast_pos (by omega)
  have hlt_inv : (1 : Rat) / ε < ((n + 2 : Nat) : Rat) := by
    have hcast : ((n + 2 : Nat) : Rat) = (n : Rat) + 2 := by rw [Rat.natCast_add]; grind
    rw [hcast]; grind
  have h1 : (1 : Rat) / ((n + 2 : Nat) : Rat) < ε := by
    rw [rat_div_lt_iff hn2_pos]
    have h2 := (rat_div_lt_iff hε).mp hlt_inv
    grind
  grind

theorem thm_u5_4_shared_bias_cancellation
    {m : Nat} (p sA0 sB0 b : Fin m → Rat) :
    (∀ i, (sA0 i + b i) - (sB0 i + b i) = sA0 i - sB0 i) ∧
    expect p (fun i => (sA0 i + b i) - (sB0 i + b i)) = expect p (fun i => sA0 i - sB0 i) ∧
    distSq (fun i => sA0 i + b i) (fun i => sB0 i + b i) = distSq sA0 sB0 := by
  refine ⟨fun i => by grind, ?_, ?_⟩
  · unfold expect; exact sumFin_congr (fun i => by grind)
  · unfold distSq normSq dot; exact sumFin_congr (fun i => by grind)

private theorem varFin_nonneg {m : Nat} {p : Fin m → Rat} (hp : IsProbDist p) (X : Fin m → Rat) :
    0 ≤ varFin p X := by
  unfold varFin covFin expect
  exact sumFin_nonneg (fun i => Rat.mul_nonneg (hp.nonneg i) (sq_nonneg _))

private theorem varFin_sub_scale {m : Nat} (p Y f : Fin m → Rat) (lam : Rat) :
    varFin p (fun i => Y i - lam * f i) =
      varFin p Y - 2 * lam * covFin p Y f + (lam * lam) * varFin p f := by
  have hmean : expect p (fun i => Y i - lam * f i) = expect p Y - lam * expect p f := by
    unfold expect
    rw [sumFin_congr (g := fun i => p i * Y i - lam * (p i * f i)) (fun i => by grind),
      sumFin_sub, sumFin_mul_left]
  unfold varFin covFin
  dsimp only
  rw [hmean]
  have h1 : expect p (fun i => (Y i - lam * f i - (expect p Y - lam * expect p f)) *
      (Y i - lam * f i - (expect p Y - lam * expect p f))) =
      sumFin (fun i =>
        (p i * ((Y i - expect p Y) * (Y i - expect p Y)) -
          (2 * lam) * (p i * ((Y i - expect p Y) * (f i - expect p f)))) +
        (lam * lam) * (p i * ((f i - expect p f) * (f i - expect p f)))) := by
    unfold expect; exact sumFin_congr (fun i => by grind)
  rw [h1, sumFin_add, sumFin_sub, sumFin_mul_left, sumFin_mul_left]
  rfl

theorem thm_u5_4_ppi_unbiased_and_variance_contraction
    {m m_u : Nat} (p : Fin m → Rat) (hp : IsProbDist p)
    (p_u : Fin m_u → Rat) (Y f : Fin m → Rat) (f_tilde : Fin m_u → Rat)
    (h_unlabeled_mean : expect p_u f_tilde = expect p f)
    (n N : Rat) (hn : 0 < n) (hN : 0 < N) (hvf : 0 < varFin p f) :
    (∀ lam : Rat, expect p Y + lam * (expect p_u f_tilde - expect p f) = expect p Y) ∧
    (∀ lam : Rat,
      ppiVar p Y f n N lam =
        ((1 + n / N) * varFin p f / n) * (lam * lam) -
          2 * (covFin p Y f / n) * lam + varFin p Y / n) ∧
    (∀ lam : Rat, ppiVar p Y f n N (ppiLambdaStar p Y f n N) ≤ ppiVar p Y f n N lam) ∧
    (∀ lam : Rat,
      ppiVar p Y f n N lam = ppiVar p Y f n N (ppiLambdaStar p Y f n N) ↔
        lam = ppiLambdaStar p Y f n N) ∧
    ppiVar p Y f n N (ppiLambdaStar p Y f n N) =
      varFin p Y / n - (covFin p Y f * covFin p Y f) / (n * varFin p f * (1 + n / N)) ∧
    ppiVar p Y f n N (ppiLambdaStar p Y f n N) ≤ varFin p Y / n ∧
    (ppiVar p Y f n N (ppiLambdaStar p Y f n N) < varFin p Y / n ↔ covFin p Y f ≠ 0) ∧
    0 ≤ ppiVar p Y f n N (ppiLambdaStar p Y f n N) ∧
    (covFin p Y f = 0 → ppiLambdaStar p Y f n N = 0) := by
  have hfactor_pos : 0 < 1 + n / N := by
    have := rat_div_pos hn hN; grind
  let a : Rat := (1 + n / N) * varFin p f / n
  let b : Rat := covFin p Y f / n
  let c : Rat := varFin p Y / n
  have ha_pos : 0 < a := rat_div_pos (Rat.mul_pos hfactor_pos hvf) hn
  have ha_ne : a ≠ 0 := by grind
  have hquad : ∀ lam : Rat, ppiVar p Y f n N lam = a * (lam * lam) - 2 * b * lam + c := by
    intro lam
    unfold ppiVar a b c
    rw [varFin_sub_scale p Y f lam]
    have hsplit : ((1 + n / N) * varFin p f / n) * (lam * lam) =
        ((lam * lam) * varFin p f) / n + ((lam * lam) * varFin p f) / N := by
      have h1 : (1 + n / N) / n = 1 / n + 1 / N := by
        rw [← rat_div_add_div_same]
        have hnn : (n / N) / n = 1 / N := by
          apply (rat_div_eq_iff (by grind)).mpr
          rw [Rat.div_def, Rat.div_def]; grind
        rw [hnn]
      calc ((1 + n / N) * varFin p f / n) * (lam * lam)
          = ((1 + n / N) / n) * ((lam * lam) * varFin p f) := by
              rw [Rat.div_def, Rat.div_def]; grind
        _ = (1 / n + 1 / N) * ((lam * lam) * varFin p f) := by rw [h1]
        _ = ((lam * lam) * varFin p f) / n + ((lam * lam) * varFin p f) / N := by
              rw [Rat.div_def, Rat.div_def, Rat.div_def, Rat.div_def]; grind
    rw [← rat_div_add_div_same, ← rat_div_sub_div_same, hsplit]
    have hmid : 2 * (covFin p Y f / n) * lam = (2 * lam * covFin p Y f) / n := by
      rw [Rat.div_def, Rat.div_def]; grind
    rw [hmid]; grind
  have hba_eq : b / a = ppiLambdaStar p Y f n N := by
    unfold b a ppiLambdaStar
    have hden_ne : varFin p f * (1 + n / N) ≠ 0 := by
      have := Rat.mul_pos hvf hfactor_pos; grind
    apply (rat_div_eq_iff ha_ne).mpr
    have h1 : (covFin p Y f / (varFin p f * (1 + n / N))) * ((1 + n / N) * varFin p f) =
        covFin p Y f := by
      rw [Rat.mul_comm (1 + n / N)]
      exact rat_div_mul_cancel hden_ne
    calc covFin p Y f / n
        = ((covFin p Y f / (varFin p f * (1 + n / N))) * ((1 + n / N) * varFin p f)) / n := by
            rw [h1]
      _ = (covFin p Y f / (varFin p f * (1 + n / N))) * (((1 + n / N) * varFin p f) / n) := by
            rw [Rat.div_def, Rat.div_def]; grind
  have hbb_eq : (b * b) / a =
      (covFin p Y f * covFin p Y f) / (n * varFin p f * (1 + n / N)) := by
    unfold b a
    have hden_ne : n * varFin p f * (1 + n / N) ≠ 0 := by
      have := Rat.mul_pos (Rat.mul_pos hn hvf) hfactor_pos; grind
    apply (rat_div_eq_iff ha_ne).mpr
    have hL : (covFin p Y f / n * (covFin p Y f / n)) * (n * n) = covFin p Y f * covFin p Y f := by
      have hc := rat_div_mul_cancel (a := covFin p Y f) (b := n) (by grind)
      calc (covFin p Y f / n * (covFin p Y f / n)) * (n * n)
          = ((covFin p Y f / n) * n) * ((covFin p Y f / n) * n) := by grind
        _ = covFin p Y f * covFin p Y f := by rw [hc]
    have hR : ((covFin p Y f * covFin p Y f) / (n * varFin p f * (1 + n / N)) *
        ((1 + n / N) * varFin p f / n)) * (n * n) = covFin p Y f * covFin p Y f := by
      have hc1 : (((1 + n / N) * varFin p f) / n) * n = (1 + n / N) * varFin p f :=
        rat_div_mul_cancel (by grind)
      have hc2 := rat_div_mul_cancel (a := covFin p Y f * covFin p Y f)
        (b := n * varFin p f * (1 + n / N)) hden_ne
      calc ((covFin p Y f * covFin p Y f) / (n * varFin p f * (1 + n / N)) *
              ((1 + n / N) * varFin p f / n)) * (n * n)
          = ((covFin p Y f * covFin p Y f) / (n * varFin p f * (1 + n / N))) *
              ((((1 + n / N) * varFin p f / n) * n) * n) := by grind
        _ = ((covFin p Y f * covFin p Y f) / (n * varFin p f * (1 + n / N))) *
              (n * varFin p f * (1 + n / N)) := by rw [hc1]; grind
        _ = covFin p Y f * covFin p Y f := hc2
    have hmul_eq : (covFin p Y f / n * (covFin p Y f / n)) * (n * n) =
        ((covFin p Y f * covFin p Y f) / (n * varFin p f * (1 + n / N)) *
          ((1 + n / N) * varFin p f / n)) * (n * n) := by rw [hL, hR]
    have hnn_ne : n * n ≠ 0 := by have := Rat.mul_pos hn hn; grind
    have hfin := congrArg (fun z => z * (n * n)⁻¹) hmul_eq
    rw [Rat.mul_assoc, Rat.mul_inv_cancel (n * n) hnn_ne, Rat.mul_one,
      Rat.mul_assoc, Rat.mul_inv_cancel (n * n) hnn_ne, Rat.mul_one] at hfin
    exact hfin
  have hmin_val : ppiVar p Y f n N (ppiLambdaStar p Y f n N) =
      varFin p Y / n - (covFin p Y f * covFin p Y f) / (n * varFin p f * (1 + n / N)) := by
    rw [hquad, ← hba_eq, quad_vertex_attained a b c ha_ne, hbb_eq]
  refine ⟨?_, hquad, ?_, ?_, hmin_val, ?_, ?_, ?_, ?_⟩
  · intro lam; rw [h_unlabeled_mean]; grind
  · intro lam
    rw [hquad (ppiLambdaStar p Y f n N), hquad lam, ← hba_eq, quad_vertex_attained a b c ha_ne]
    exact quad_vertex_min a b c lam ha_pos
  · intro lam
    rw [hquad lam, hquad (ppiLambdaStar p Y f n N), ← hba_eq,
      quad_vertex_attained a b c ha_ne, quad_vertex_identity a b c lam ha_ne]
    constructor
    · intro h
      have h0 : a * ((lam - b / a) * (lam - b / a)) = 0 := by grind
      by_cases heq : lam = b / a
      · exact heq
      · exfalso
        have hp' := Rat.mul_pos ha_pos (sq_pos_of_ne_zero (x := lam - b / a) (by grind))
        grind
    · intro h; rw [h]; grind
  · rw [hmin_val]
    have hden_pos : 0 < n * varFin p f * (1 + n / N) :=
      Rat.mul_pos (Rat.mul_pos hn hvf) hfactor_pos
    have hnn := rat_div_nonneg (sq_nonneg (covFin p Y f)) hden_pos
    grind
  · rw [hmin_val]
    have hden_pos : 0 < n * varFin p f * (1 + n / N) :=
      Rat.mul_pos (Rat.mul_pos hn hvf) hfactor_pos
    constructor
    · intro hlt hc0
      rw [hc0] at hlt; grind
    · intro hne
      have hpos := rat_div_pos (sq_pos_of_ne_zero hne) hden_pos
      grind
  · unfold ppiVar
    have hvf_nn : 0 ≤ varFin p f := Rat.le_of_lt hvf
    have h1 := rat_div_nonneg (varFin_nonneg hp (fun i => Y i - ppiLambdaStar p Y f n N * f i)) hn
    have h2 := rat_div_nonneg (Rat.mul_nonneg (sq_nonneg (ppiLambdaStar p Y f n N)) hvf_nn) hN
    have h3 : (ppiLambdaStar p Y f n N * ppiLambdaStar p Y f n N * varFin p f) / N =
        ((ppiLambdaStar p Y f n N * ppiLambdaStar p Y f n N) * varFin p f) / N := rfl
    grind
  · intro hc0
    unfold ppiLambdaStar
    rw [hc0]; grind

/-! ## Group 6: `U6.1` Proofs -/

theorem thm_u6_1_reopold_skew_mixture_envelope
    (lam p_T p_S : Rat)
    (hlam0 : 0 < lam) (hlam_half : lam < (1 : Rat) / 2)
    (hpT : 0 ≤ p_T) (hpS : 0 ≤ p_S) (hpos : 0 < p_T + p_S) :
    0 < lam * p_T + (1 - lam) * p_S ∧
    0 < (1 - lam) * p_T + lam * p_S ∧
    lam / (1 - lam) ≤ reopoldSymRatio lam p_T p_S ∧
    reopoldSymRatio lam p_T p_S ≤ (1 - lam) / lam ∧
    (p_T = 0 → reopoldSymRatio lam p_T p_S = lam / (1 - lam)) ∧
    (p_S = 0 → reopoldSymRatio lam p_T p_S = (1 - lam) / lam) ∧
    (1 < reopoldSymRatio lam p_T p_S ↔ p_S < p_T) ∧
    (reopoldSymRatio lam p_T p_S = 1 ↔ p_T = p_S) ∧
    (0 < p_S →
      lam / (1 - lam) ≤ reopoldClipRatio lam p_T p_S ∧
      (p_S ≤ p_T → reopoldClipRatio lam p_T p_S = p_T / p_S)) := by
  have h1m : 0 < 1 - lam := by grind
  have h1m2 : 0 < 1 - 2 * lam := by grind
  have hden_pos : 0 < lam * p_T + (1 - lam) * p_S := by
    have h1 : 0 < lam * (p_T + p_S) := Rat.mul_pos hlam0 hpos
    have h2 : 0 ≤ (1 - 2 * lam) * p_S := Rat.mul_nonneg (by grind) hpS
    grind
  have hnum_pos : 0 < (1 - lam) * p_T + lam * p_S := by
    have h1 : 0 < lam * (p_T + p_S) := Rat.mul_pos hlam0 hpos
    have h2 : 0 ≤ (1 - 2 * lam) * p_T := Rat.mul_nonneg (by grind) hpT
    grind
  refine ⟨hden_pos, hnum_pos, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold reopoldSymRatio
    rw [rat_div_le_div_iff h1m hden_pos]
    have h1 : 0 ≤ (1 - 2 * lam) * p_T := Rat.mul_nonneg (by grind) hpT
    grind
  · unfold reopoldSymRatio
    rw [rat_div_le_div_iff hden_pos hlam0]
    have h1 : 0 ≤ (1 - 2 * lam) * p_S := Rat.mul_nonneg (by grind) hpS
    grind
  · intro hpT0
    unfold reopoldSymRatio; rw [hpT0]
    have hpS_pos : 0 < p_S := by grind
    apply (rat_div_eq_iff (by have := Rat.mul_pos h1m hpS_pos; grind)).mpr
    have hc := rat_div_mul_cancel (a := lam) (b := 1 - lam) (by grind)
    calc (1 - lam) * 0 + lam * p_S = (lam / (1 - lam) * (1 - lam)) * p_S := by rw [hc]; grind
      _ = lam / (1 - lam) * (lam * 0 + (1 - lam) * p_S) := by grind
  · intro hpS0
    unfold reopoldSymRatio; rw [hpS0]
    have hpT_pos : 0 < p_T := by grind
    apply (rat_div_eq_iff (by have := Rat.mul_pos hlam0 hpT_pos; grind)).mpr
    have hc := rat_div_mul_cancel (a := 1 - lam) (b := lam) (by grind)
    calc (1 - lam) * p_T + lam * 0 = ((1 - lam) / lam * lam) * p_T := by rw [hc]; grind
      _ = (1 - lam) / lam * (lam * p_T + (1 - lam) * 0) := by grind
  · unfold reopoldSymRatio
    rw [rat_lt_div_iff hden_pos]
    constructor
    · intro h
      by_cases hlt : p_S < p_T
      · exact hlt
      · exfalso
        have hd : 0 ≤ (1 - 2 * lam) * (p_S - p_T) := Rat.mul_nonneg (by grind) (by grind)
        grind
    · intro h
      have hd : 0 < (1 - 2 * lam) * (p_T - p_S) := Rat.mul_pos h1m2 (by grind)
      grind
  · unfold reopoldSymRatio
    rw [rat_div_eq_iff (by grind)]
    constructor
    · intro h
      have h0 : (1 - 2 * lam) * (p_T - p_S) = 0 := by grind
      have hne : 1 - 2 * lam ≠ 0 := by grind
      have hm := congrArg (fun z => (1 - 2 * lam)⁻¹ * z) h0
      simp only [← Rat.mul_assoc, Rat.inv_mul_cancel (1 - 2 * lam) hne, Rat.one_mul, Rat.mul_zero] at hm
      grind
    · intro h; rw [h]; grind
  · intro hpS_pos
    unfold reopoldClipRatio rmax
    constructor
    · split <;> grind
    · intro hle
      have h1 : lam / (1 - lam) < 1 := (rat_div_lt_iff h1m).mpr (by grind)
      have h2 : 1 ≤ p_T / p_S := (rat_le_div_iff hpS_pos).mpr (by grind)
      split <;> grind

theorem thm_u6_1_dr_grpo_length_bias
    (A L1 L2 : Rat) (hA : A < 0) (hL1 : 0 < L1) (hL12 : L1 < L2) :
    (-A) / L2 < (-A) / L1 ∧ A / L1 < A / L2 := by
  have hL2 : 0 < L2 := by grind
  have hpos : (-A) / L2 < (-A) / L1 := by
    rw [rat_div_lt_div_iff hL2 hL1]
    have hd : 0 < (-A) * (L2 - L1) := Rat.mul_pos (by grind) (by grind)
    grind
  refine ⟨hpos, ?_⟩
  have hneg1 : (-A) / L1 = -(A / L1) := by rw [Rat.div_def, Rat.div_def]; grind
  have hneg2 : (-A) / L2 = -(A / L2) := by rw [Rat.div_def, Rat.div_def]; grind
  grind

private theorem le_minFin_iff : {m : Nat} → (f : Fin (m + 1) → Rat) → (τ : Rat) →
    (τ ≤ minFin f ↔ ∀ j : Fin (m + 1), τ ≤ f j)
  | 0, f, τ => by
      simp only [minFin]
      constructor
      · intro h j
        have hj : j = 0 := Fin.ext (by omega)
        rw [hj]; exact h
      · intro h; exact h 0
  | m + 1, f, τ => by
      simp only [minFin]
      have ih := le_minFin_iff (m := m) (fun i => f i.succ) τ
      have hrmin : ∀ a b : Rat, τ ≤ rmin a b ↔ τ ≤ a ∧ τ ≤ b := by
        intro a b; unfold rmin; split <;> grind
      rw [hrmin, ih]
      constructor
      · rintro ⟨h0, hs⟩ j
        cases j using Fin.cases with
        | zero => exact h0
        | succ k => exact hs k
      · intro h
        exact ⟨h 0, fun k => h k.succ⟩

theorem thm_u6_1_pessimistic_min_fpr_and_tpr_dual
    {m n : Nat} (R : Fin (m + 1) → Fin n → Rat) (τ : Rat)
    (p_inv p_val : Fin n → Rat)
    (h_inv : IsProbDist p_inv) (h_val : IsProbDist p_val) :
    (∀ i, τ ≤ minFin (fun j => R j i) ↔ ∀ j, τ ≤ R j i) ∧
    probEvent p_inv (fun i => decide (τ ≤ minFin (fun j => R j i))) ≤
      minFin (fun j => probEvent p_inv (fun i => decide (τ ≤ R j i))) ∧
    probEvent p_val (fun i => decide (τ ≤ minFin (fun j => R j i))) ≤
      minFin (fun j => probEvent p_val (fun i => decide (τ ≤ R j i))) := by
  have hiff : ∀ i, τ ≤ minFin (fun j => R j i) ↔ ∀ j, τ ≤ R j i :=
    fun i => le_minFin_iff (fun j => R j i) τ
  have hmono_gen : ∀ (p : Fin n → Rat), IsProbDist p →
      probEvent p (fun i => decide (τ ≤ minFin (fun j => R j i))) ≤
        minFin (fun j => probEvent p (fun i => decide (τ ≤ R j i))) := by
    intro p hp
    rw [le_minFin_iff]
    intro j
    apply probEvent_mono hp
    intro i hi
    have h1 : τ ≤ minFin (fun r => R r i) := of_decide_eq_true hi
    exact decide_eq_true ((hiff i).mp h1 j)
  exact ⟨hiff, hmono_gen p_inv h_inv, hmono_gen p_val h_val⟩

private theorem sumBoolVec_const_zero : {m : Nat} →
    sumBoolVec (fun (_ : Fin m → Bool) => (0 : Rat)) = 0
  | 0 => rfl
  | m + 1 => by
      simp only [sumBoolVec, sumBoolVec_const_zero (m := m)]; grind

private theorem sumBoolVec_mul_left : {m : Nat} → (c : Rat) → (f : (Fin m → Bool) → Rat) →
    sumBoolVec (fun b => c * f b) = c * sumBoolVec f
  | 0, _, _ => rfl
  | m + 1, c, f => by
      simp only [sumBoolVec, sumBoolVec_mul_left (m := m)]
      grind

private theorem sumBoolVec_congr : {m : Nat} → {f g : (Fin m → Bool) → Rat} →
    (∀ b, f b = g b) → sumBoolVec f = sumBoolVec g
  | 0, _, _, h => h _
  | m + 1, f, g, h => by
      simp only [sumBoolVec]
      rw [sumBoolVec_congr (m := m) (fun tail => h (Fin.cases false tail)),
        sumBoolVec_congr (m := m) (fun tail => h (Fin.cases true tail))]

theorem thm_u6_1_pessimistic_min_independent_product
    {m : Nat} (q : Fin m → Rat)
    (hq0 : ∀ j, 0 ≤ q j) (hq1 : ∀ j, q j ≤ 1) :
    (∀ b : Fin m → Bool, 0 ≤ indepWeight q b) ∧
    sumBoolVec (indepWeight q) = 1 ∧
    sumBoolVec (fun b => if allTrue b then indepWeight q b else 0) = prodFin q := by
  induction m with
  | zero =>
      refine ⟨fun _ => by unfold indepWeight; grind, by simp [sumBoolVec, indepWeight],
        by simp [sumBoolVec, allTrue, indepWeight, prodFin]⟩
  | succ k ih =>
      obtain ⟨ih_nn, ih_sum, ih_all⟩ := ih (fun i => q i.succ) (fun i => hq0 i.succ) (fun i => hq1 i.succ)
      refine ⟨?_, ?_, ?_⟩
      · intro b
        simp only [indepWeight]
        have h0 : 0 ≤ (if b 0 then q 0 else 1 - q 0) := by
          cases b 0
          · have := hq1 0; simp; grind
          · have := hq0 0; simp; grind
        exact Rat.mul_nonneg h0 (ih_nn (fun i => b i.succ))
      · simp only [sumBoolVec]
        have hf : sumBoolVec (fun tail => indepWeight q (Fin.cases false tail)) = 1 - q 0 := by
          have h1 : sumBoolVec (fun tail => indepWeight q (Fin.cases false tail)) =
              sumBoolVec (fun tail => (1 - q 0) * indepWeight (fun i => q i.succ) tail) :=
            sumBoolVec_congr (fun tail => by simp [indepWeight])
          rw [h1, sumBoolVec_mul_left, ih_sum]; grind
        have ht : sumBoolVec (fun tail => indepWeight q (Fin.cases true tail)) = q 0 := by
          have h1 : sumBoolVec (fun tail => indepWeight q (Fin.cases true tail)) =
              sumBoolVec (fun tail => q 0 * indepWeight (fun i => q i.succ) tail) :=
            sumBoolVec_congr (fun tail => by simp [indepWeight])
          rw [h1, sumBoolVec_mul_left, ih_sum]; grind
        rw [hf, ht]; grind
      · simp only [sumBoolVec, prodFin]
        have hf : sumBoolVec (fun tail =>
            if allTrue (Fin.cases false tail) then indepWeight q (Fin.cases false tail) else 0) = 0 := by
          rw [sumBoolVec_congr (g := fun _ => (0 : Rat)) (fun tail => by simp [allTrue]),
            sumBoolVec_const_zero]
        have ht : sumBoolVec (fun tail =>
            if allTrue (Fin.cases true tail) then indepWeight q (Fin.cases true tail) else 0) =
            q 0 * prodFin (fun i => q i.succ) := by
          have h1 : sumBoolVec (fun tail =>
              if allTrue (Fin.cases true tail) then indepWeight q (Fin.cases true tail) else 0) =
              sumBoolVec (fun tail =>
                q 0 * (if allTrue tail then indepWeight (fun i => q i.succ) tail else 0)) :=
            sumBoolVec_congr (fun tail => by
              simp only [allTrue, Fin.cases_zero, Bool.true_and, Fin.cases_succ, indepWeight, ↓reduceIte]
              cases allTrue tail <;> simp)
          rw [h1, sumBoolVec_mul_left, ih_all]
        rw [hf, ht]; grind

private theorem prodFin_pos {m : Nat} {q : Fin m → Rat} (hq : ∀ j, 0 < q j) : 0 < prodFin q := by
  induction m with
  | zero => unfold prodFin; grind
  | succ k ih =>
      change 0 < q 0 * prodFin (fun i => q i.succ)
      exact Rat.mul_pos (hq 0) (ih (fun i => hq i.succ))

private theorem prodFin_lt_one {m : Nat} {q : Fin (m + 1) → Rat}
    (hq0 : ∀ j, 0 < q j) (hq1 : ∀ j, q j < 1) : prodFin q < 1 := by
  induction m with
  | zero =>
      change q 0 * 1 < 1; have := hq1 0; grind
  | succ k ih =>
      change q 0 * prodFin (fun i => q i.succ) < 1
      have hrest_lt := ih (fun i => hq0 i.succ) (fun i => hq1 i.succ)
      have hrest_pos := prodFin_pos (fun i => hq0 i.succ)
      have hq0_lt := hq1 0
      have hd : 0 < (1 - q 0) * prodFin (fun i => q i.succ) := Rat.mul_pos (by grind) hrest_pos
      grind

private theorem prodFin_le_minFin : {m : Nat} → (q : Fin (m + 1) → Rat) →
    (∀ j, 0 < q j) → (∀ j, q j < 1) →
    ∀ j : Fin (m + 1), prodFin q ≤ q j
  | 0, q, _, _, j => by
      have hj : j = 0 := Fin.ext (by omega)
      rw [hj]; change q 0 * 1 ≤ q 0; grind
  | m + 1, q, hq0, hq1, j => by
      cases j using Fin.cases with
      | zero =>
          change q 0 * prodFin (fun i => q i.succ) ≤ q 0
          have hrest := prodFin_lt_one (fun i => hq0 i.succ) (fun i => hq1 i.succ)
          have hd : 0 ≤ q 0 * (1 - prodFin (fun i => q i.succ)) :=
            Rat.mul_nonneg (by have := hq0 0; grind) (by grind)
          grind
      | succ k =>
          change q 0 * prodFin (fun i => q i.succ) ≤ q k.succ
          have ih := prodFin_le_minFin (m := m) (fun i => q i.succ)
            (fun i => hq0 i.succ) (fun i => hq1 i.succ) k
          have hrest_pos := prodFin_pos (fun i => hq0 i.succ)
          have h1 : q 0 * prodFin (fun i => q i.succ) ≤ prodFin (fun i => q i.succ) := by
            have hd : 0 ≤ (1 - q 0) * prodFin (fun i => q i.succ) :=
              Rat.mul_nonneg (by have := hq1 0; grind) (by grind)
            grind
          grind

theorem thm_u6_1_pessimistic_min_independent_strict_contraction
    {k : Nat} (q : Fin (k + 2) → Rat)
    (hq0 : ∀ j, 0 < q j) (hq1 : ∀ j, q j < 1) :
    prodFin q < minFin q := by
  have hlt_all : ∀ j : Fin (k + 2), prodFin q < q j := by
    intro j
    cases j using Fin.cases with
    | zero =>
        change q 0 * prodFin (fun i => q i.succ) < q 0
        have hrest_lt := prodFin_lt_one (fun i => hq0 i.succ) (fun i => hq1 i.succ)
        have hd : 0 < q 0 * (1 - prodFin (fun i => q i.succ)) :=
          Rat.mul_pos (hq0 0) (by grind)
        grind
    | succ r =>
        change q 0 * prodFin (fun i => q i.succ) < q r.succ
        have hle := prodFin_le_minFin (fun i => q i.succ) (fun i => hq0 i.succ) (fun i => hq1 i.succ) r
        have hrest_pos := prodFin_pos (fun i => hq0 i.succ)
        have hd : 0 < (1 - q 0) * prodFin (fun i => q i.succ) :=
          Rat.mul_pos (by have := hq1 0; grind) hrest_pos
        grind
  -- Convert `∀ j, c < f j` into `c < minFin f`!
  have hlt_min : ∀ {m : Nat} (f : Fin (m + 1) → Rat) (c : Rat),
      (∀ j, c < f j) → c < minFin f := by
    intro m
    induction m with
    | zero => intro f c h; exact h 0
    | succ m' ih =>
        intro f c h
        simp only [minFin]
        have h0 := h 0
        have hr := ih (fun i => f i.succ) c (fun i => h i.succ)
        unfold rmin; split <;> grind
  exact hlt_min q (prodFin q) hlt_all
