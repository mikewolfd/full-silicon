import Init.Data.Rat

/-!
# Theorem #2: Stability, Non-Normal Limit Cycles, and Optimal Decay `γ⋆`
# for Double-Quantized Leaky Error Feedback (`int8_ef4` / `int6_ef4`)

Self-contained pure-kernel Lean 4.36 formalization (`Init.Data.Rat` only, zero Mathlib,
zero `sorry`, zero `native_decide`, zero custom axioms).

Covers BOTH update architectures in contractive dynamical systems `S_t = A_t S_{t-1} + B_t`:
1. **Model I (Pre-Transition Residual Restoration — exact `gdn_kernels.py` `int8_ef4`)**:
   `S_load_{t-1} = X_{t-1} + γ e_{t-1}`, `U_t = A_t S_load_{t-1} + B_t`,
   `X_t = Q_b(U_t)`, `e_t = Q_{b_ef}(U_t - X_t)`.
2. **Model II (Post-Transition Leaky Error Feedback / ΣΔ)**:
   `U_t = A_t X_{t-1} + B_t + γ e_{t-1}`, `X_t = Q_b(U_t)`, `e_t = Q_{b_ef}(U_t - X_t)`.

Includes fixed unit-step unbounded-integer `qRoundEven` (ties-to-even over `Rat`, abstracting
BF16 block scales/`[-127, 127]` clamping), cell-list antiderivative moments (`131/132` for `/14`,
`1` for `/15`, without measure theory), 2×2 rational Loewner PSD (`Q_II(γ) - Q_I(α) ⪰ 0`) &
algebraic Lyapunov `γ_SS,II⋆ = α · tr(MA) / tr(M)` (no `D×D`/`ρ(A)<1` series), non-normal limit
cycles + `m=1` 10-step extinction at `γ⋆`, and high-`g` (`19/20 > 15/16`) Model-I fixed point.
-/

/-! ## Section 0: Elementary `Rat` Absolute Value, Power, and Order Helpers -/

def rabs (x : Rat) : Rat := if 0 ≤ x then x else -x

theorem rabs_nonneg (x : Rat) : 0 ≤ rabs x := by
  unfold rabs; split <;> grind

theorem rabs_eq_self {x : Rat} (h : 0 ≤ x) : rabs x = x := by
  unfold rabs; simp [h]

theorem rabs_eq_neg {x : Rat} (h : x ≤ 0) : rabs x = -x := by
  unfold rabs; split <;> grind

theorem rabs_neg (x : Rat) : rabs (-x) = rabs x := by
  unfold rabs; split <;> split <;> grind

theorem rabs_add_le (x y : Rat) : rabs (x + y) ≤ rabs x + rabs y := by
  unfold rabs; split <;> split <;> split <;> grind

theorem rabs_sub_le (x y : Rat) : rabs (x - y) ≤ rabs x + rabs y := by
  unfold rabs; split <;> split <;> split <;> grind

theorem rabs_mul (x y : Rat) : rabs (x * y) = rabs x * rabs y := by
  unfold rabs
  by_cases hx : 0 ≤ x <;> by_cases hy : 0 ≤ y
  · have hxy : 0 ≤ x * y := Rat.mul_nonneg hx hy
    simp [hx, hy, hxy]
  · have hny : 0 ≤ -y := by grind
    have hxy' : 0 ≤ x * (-y) := Rat.mul_nonneg hx hny
    by_cases hz : 0 ≤ x * y
    · simp [hx, hy, hz]; grind
    · simp [hx, hy, hz]; grind
  · have hnx : 0 ≤ -x := by grind
    have hxy' : 0 ≤ (-x) * y := Rat.mul_nonneg hnx hy
    by_cases hz : 0 ≤ x * y
    · simp [hx, hy, hz]; grind
    · simp [hx, hy, hz]; grind
  · have hnx : 0 ≤ -x := by grind
    have hny : 0 ≤ -y := by grind
    have hxy' : 0 ≤ (-x) * (-y) := Rat.mul_nonneg hnx hny
    have hxy : 0 ≤ x * y := by grind
    simp [hx, hy, hxy]; grind

def rpow (g : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => g * rpow g n

theorem rpow_nonneg {g : Rat} (hg : 0 ≤ g) (n : Nat) : 0 ≤ rpow g n := by
  induction n with
  | zero => unfold rpow; grind
  | succ k ih => unfold rpow; exact Rat.mul_nonneg hg ih

theorem rpow_le_one {g : Rat} (hg0 : 0 ≤ g) (hg1 : g ≤ 1) (n : Nat) : rpow g n ≤ 1 := by
  induction n with
  | zero => unfold rpow; grind
  | succ k ih =>
    unfold rpow
    have h1 : g * rpow g k ≤ g * 1 := Rat.mul_le_mul_of_nonneg_left ih hg0
    grind

theorem rat_mul_div_cancel_of_ne_zero (a b : Rat) (hb : b ≠ 0) : (a / b) * b = a := by
  rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ hb, Rat.mul_one]

theorem rat_mul_div_cancel_right (a b : Rat) (hb : b ≠ 0) : (a * b) / b = a := by
  rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel _ hb, Rat.mul_one]

theorem geom_step (g : Rat) (n : Nat) (hg : 1 - g ≠ 0) :
    g * ((1 - rpow g n) / (1 - g)) + 1 = (1 - rpow g (n + 1)) / (1 - g) := by
  have h1 : (g * ((1 - rpow g n) / (1 - g)) + 1) * (1 - g) = 1 - g * rpow g n := by
    have hmul : g * ((1 - rpow g n) / (1 - g)) * (1 - g) = g * (1 - rpow g n) := by
      rw [Rat.mul_assoc, rat_mul_div_cancel_of_ne_zero _ _ hg]
    grind
  have h2 : ((1 - rpow g (n + 1)) / (1 - g)) * (1 - g) = 1 - g * rpow g n := by
    rw [rat_mul_div_cancel_of_ne_zero _ _ hg]
    rfl
  have h3 : (g * ((1 - rpow g n) / (1 - g)) + 1) * (1 - g) =
      ((1 - rpow g (n + 1)) / (1 - g)) * (1 - g) := by
    rw [h1, h2]
  have h4 := congrArg (fun z => z * (1 - g)⁻¹) h3
  simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hg, Rat.mul_one] at h4
  exact h4

theorem sq_nonneg (x : Rat) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Rat.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := by grind
    have h := Rat.mul_nonneg hnx hnx
    grind

theorem sq_pos_of_ne_zero {x : Rat} (hx : x ≠ 0) : 0 < x * x := by
  have h0 : 0 ≤ x * x := sq_nonneg x
  by_cases hgt : 0 < x * x
  · exact hgt
  · exfalso
    have hzero : x * x = 0 := by grind
    have hmul := congrArg (fun z => z * x⁻¹) hzero
    simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hx, Rat.mul_one, Rat.zero_mul] at hmul
    exact hx hmul

theorem int_eq_of_rat_abs_lt_one {a b : Int}
    (h1 : (-1 : Rat) < (a : Rat) - (b : Rat)) (h2 : (a : Rat) - (b : Rat) < (1 : Rat)) :
    a = b := by
  by_cases h : a = b
  · exact h
  · exfalso
    have hcases : a - b ≥ 1 ∨ a - b ≤ -1 := by omega
    rcases hcases with hp | hn
    · have hle : ((1 : Int) : Rat) ≤ ((a - b : Int) : Rat) := Rat.intCast_le_intCast.mpr hp
      grind
    · have hle : ((a - b : Int) : Rat) ≤ ((-1 : Int) : Rat) := Rat.intCast_le_intCast.mpr hn
      grind

theorem int_le_of_rat_lt_add_one {a b : Int} (h : (a : Rat) < (b : Rat) + 1) : a ≤ b := by
  by_cases hle : a ≤ b
  · exact hle
  · exfalso
    have hge : b + 1 ≤ a := by omega
    have hcast : ((b + 1 : Int) : Rat) ≤ (a : Rat) := Rat.intCast_le_intCast.mpr hge
    grind

/-! ## Section 1: Exact Rational Quantizers (`qRoundEven` [IEEE-754 `rint`], `qRound`, `qEf4Even`, `qEf4C15`) -/

/-- Fixed unit-step unbounded-integer IEEE-754 round-half-to-even over `Rat` (abstracting BF16 scales/`[-127, 127]` clamping). -/
def qRoundEven (x : Rat) : Int :=
  let f := x.floor
  let rem := x - (f : Rat)
  if rem < (1 : Rat) / 2 then f
  else if (1 : Rat) / 2 < rem then f + 1
  else if f % 2 = 0 then f else f + 1

/-- Exact round-half-away-from-zero (for rounding-mode invariance checks). -/
def qRound (x : Rat) : Int :=
  if 0 ≤ x then (x + (1 : Rat) / 2).floor else -((-x + (1 : Rat) / 2).floor)

/-- Theorem 2.0a: IEEE-754 `qRoundEven` satisfies `|x - qRoundEven(x)| ≤ 1/2`. -/
theorem qRoundEven_err_le_half (x : Rat) : rabs (x - (qRoundEven x : Rat)) ≤ (1 : Rat) / 2 := by
  have h1 : (x.floor : Rat) ≤ x := Rat.floor_le x
  have h2 : x < (((x.floor + 1 : Int) : Rat)) := Rat.lt_floor_add_one x
  have h2' : x < (x.floor : Rat) + 1 := by grind
  unfold qRoundEven
  dsimp only
  split
  · unfold rabs; split <;> grind
  · split
    · unfold rabs; split <;> grind
    · split
      · unfold rabs; split <;> grind
      · unfold rabs; split <;> grind

/-- Round-half-away-from-zero `qRound` also satisfies `|x - qRound(x)| ≤ 1/2`. -/
theorem qRound_err_le_half (x : Rat) : rabs (x - (qRound x : Rat)) ≤ (1 : Rat) / 2 := by
  unfold qRound
  split
  · have h1 : ((x + (1 : Rat) / 2).floor : Rat) ≤ x + (1 : Rat) / 2 := Rat.floor_le _
    have h2 : x + (1 : Rat) / 2 < (((x + (1 : Rat) / 2).floor + 1 : Int) : Rat) :=
      Rat.lt_floor_add_one _
    have h2' : x + (1 : Rat) / 2 < ((x + (1 : Rat) / 2).floor : Rat) + 1 := by grind
    unfold rabs; split <;> grind
  · have h1 : ((-x + (1 : Rat) / 2).floor : Rat) ≤ -x + (1 : Rat) / 2 := Rat.floor_le _
    have h2 : -x + (1 : Rat) / 2 < (((-x + (1 : Rat) / 2).floor + 1 : Int) : Rat) :=
      Rat.lt_floor_add_one _
    have h2' : -x + (1 : Rat) / 2 < ((-x + (1 : Rat) / 2).floor : Rat) + 1 := by grind
    unfold rabs; split <;> grind

theorem qRoundEven_int (k : Int) : qRoundEven (k : Rat) = k := by
  have herr := qRoundEven_err_le_half (k : Rat)
  have h1 : (-1 : Rat) < (qRoundEven (k : Rat) : Rat) - (k : Rat) := by
    unfold rabs at herr; split at herr <;> grind
  have h2 : (qRoundEven (k : Rat) : Rat) - (k : Rat) < (1 : Rat) := by
    unfold rabs at herr; split at herr <;> grind
  exact int_eq_of_rat_abs_lt_one h1 h2

theorem qRound_int (k : Int) : qRound (k : Rat) = k := by
  have herr := qRound_err_le_half (k : Rat)
  have h1 : (-1 : Rat) < (qRound (k : Rat) : Rat) - (k : Rat) := by
    unfold rabs at herr; split at herr <;> grind
  have h2 : (qRound (k : Rat) : Rat) - (k : Rat) < (1 : Rat) := by
    unfold rabs at herr; split at herr <;> grind
  exact int_eq_of_rat_abs_lt_one h1 h2

theorem qRoundEven_unique {x : Rat} {k : Int}
    (hlo : (k : Rat) - (1 : Rat) / 2 < x) (hhi : x < (k : Rat) + (1 : Rat) / 2) :
    qRoundEven x = k := by
  have herr := qRoundEven_err_le_half x
  have h1 : (-1 : Rat) < (qRoundEven x : Rat) - (k : Rat) := by
    unfold rabs at herr; split at herr <;> grind
  have h2 : (qRoundEven x : Rat) - (k : Rat) < (1 : Rat) := by
    unfold rabs at herr; split at herr <;> grind
  exact int_eq_of_rat_abs_lt_one h1 h2

theorem qRound_unique {x : Rat} {k : Int}
    (hlo : (k : Rat) - (1 : Rat) / 2 < x) (hhi : x < (k : Rat) + (1 : Rat) / 2) :
    qRound x = k := by
  have herr := qRound_err_le_half x
  have h1 : (-1 : Rat) < (qRound x : Rat) - (k : Rat) := by
    unfold rabs at herr; split at herr <;> grind
  have h2 : (qRound x : Rat) - (k : Rat) < (1 : Rat) := by
    unfold rabs at herr; split at herr <;> grind
  exact int_eq_of_rat_abs_lt_one h1 h2

theorem qRoundEven_small {x : Rat} (hlo : -((1 : Rat) / 2) < x) (hhi : x < (1 : Rat) / 2) :
    qRoundEven x = 0 :=
  qRoundEven_unique (by grind) (by grind)

theorem qRound_small {x : Rat} (hlo : -((1 : Rat) / 2) < x) (hhi : x < (1 : Rat) / 2) :
    qRound x = 0 :=
  qRound_unique (by grind) (by grind)

theorem rat_floor_eq_of_bounds {x : Rat} {k : Int}
    (hlo : (k : Rat) ≤ x) (hhi : x < (k : Rat) + 1) : x.floor = k := by
  have h1 : (x.floor : Rat) ≤ x := Rat.floor_le x
  have h2 : x < (((x.floor + 1 : Int) : Rat)) := Rat.lt_floor_add_one x
  have h2' : x < (x.floor : Rat) + 1 := by grind
  exact int_eq_of_rat_abs_lt_one (by grind) (by grind)

theorem qRoundEven_int_add_half (k : Int) :
    qRoundEven ((k : Rat) + (1 : Rat) / 2) = if k % 2 = 0 then k else k + 1 := by
  unfold qRoundEven
  dsimp only
  rw [rat_floor_eq_of_bounds (k := k) (by grind) (by grind)]
  have h1 : ¬ ((k : Rat) + (1 : Rat) / 2 - (k : Rat) < (1 : Rat) / 2) := by grind
  have h2 : ¬ ((1 : Rat) / 2 < (k : Rat) + (1 : Rat) / 2 - (k : Rat)) := by grind
  simp only [h1, h2, ↓reduceIte]

def clampInt (x lo hi : Int) : Int :=
  if x < lo then lo else if hi < x then hi else x

/-- Unit-step `Rat` model of `gdn_kernels.py` 15-level residual quantizer with step `1/14` (`{-7..7}/14`, IEEE `rint`). -/
def qEf4Even (eta : Rat) : Rat :=
  (clampInt (qRoundEven (eta * 14)) (-7) 7 : Rat) / 14

/-- Unit-step `Rat` model of `gdn_kernels.py` 15-level `/14` residual quantizer under `qRound` (away-from-zero). -/
def qEf4Away (eta : Rat) : Rat :=
  (clampInt (qRound (eta * 14)) (-7) 7 : Rat) / 14

/-- Unit-step `Rat` model of sentinel-safe centered 15-level residual quantizer with step `1/15` (`{-7..7}/15`, IEEE `rint`). -/
def qEf4C15 (eta : Rat) : Rat :=
  (clampInt (qRoundEven (eta * 15)) (-7) 7 : Rat) / 15

/-- Theorem 2.0b: Shipped `/14` residual quantizer (`qEf4Even`) satisfies `|η - qEf4Even(η)| ≤ 1/28`. -/
theorem qEf4Even_err_le_one_twenty_eighth {eta : Rat} (h : rabs eta ≤ (1 : Rat) / 2) :
    rabs (eta - qEf4Even eta) ≤ (1 : Rat) / 28 := by
  have hlo : -(1 : Rat) / 2 ≤ eta := by unfold rabs at h; split at h <;> grind
  have hhi : eta ≤ (1 : Rat) / 2 := by unfold rabs at h; split at h <;> grind
  have hr := qRoundEven_err_le_half (eta * 14)
  have hbound : -(1 : Rat) / 2 ≤ eta * 14 - (qRoundEven (eta * 14) : Rat) ∧
      eta * 14 - (qRoundEven (eta * 14) : Rat) ≤ (1 : Rat) / 2 := by
    unfold rabs at hr; split at hr <;> grind
  have hq_lo : -7 ≤ qRoundEven (eta * 14) := by
    have hlt : ((-qRoundEven (eta * 14) : Int) : Rat) < ((7 : Int) : Rat) + 1 := by grind
    have := int_le_of_rat_lt_add_one hlt; omega
  have hq_hi : qRoundEven (eta * 14) ≤ 7 := by
    have hlt : (qRoundEven (eta * 14) : Rat) < ((7 : Int) : Rat) + 1 := by grind
    exact int_le_of_rat_lt_add_one hlt
  have hcl : clampInt (qRoundEven (eta * 14)) (-7) 7 = qRoundEven (eta * 14) := by
    unfold clampInt; split
    · omega
    · split
      · omega
      · rfl
  unfold qEf4Even; rw [hcl]
  unfold rabs; split <;> grind

/-- Theorem 2.0c: Promoted centered 15-level `/15` residual quantizer (`qEf4C15`) satisfies
    strictly tighter `|η - qEf4C15(η)| ≤ 1/30` for all `|η| ≤ 1/2`, AND preserves exact zero `qEf4C15(0) = 0`. -/
theorem qEf4C15_err_le_one_thirtieth {eta : Rat} (h : rabs eta ≤ (1 : Rat) / 2) :
    rabs (eta - qEf4C15 eta) ≤ (1 : Rat) / 30 := by
  have hlo : -(1 : Rat) / 2 ≤ eta := by unfold rabs at h; split at h <;> grind
  have hhi : eta ≤ (1 : Rat) / 2 := by unfold rabs at h; split at h <;> grind
  have hr := qRoundEven_err_le_half (eta * 15)
  have hbound : -(1 : Rat) / 2 ≤ eta * 15 - (qRoundEven (eta * 15) : Rat) ∧
      eta * 15 - (qRoundEven (eta * 15) : Rat) ≤ (1 : Rat) / 2 := by
    unfold rabs at hr; split at hr <;> grind
  -- Note: at eta = ±1/2, eta * 15 = ±7.5; qRoundEven(±7.5) = ±8, clamped to ±7 gives |±1/2 - (±7/15)| = 1/30!
  unfold qEf4C15 clampInt
  split
  · -- qRoundEven(eta * 15) < -7 => clamped to -7; since eta >= -1/2 and eta*15 <= -7.5 + 0.5 = -7, |eta - (-7/15)| <= 1/30
    have hq_le : qRoundEven (eta * 15) ≤ -8 := by omega
    have hq_r : (qRoundEven (eta * 15) : Rat) ≤ (-8 : Rat) := by
      have := Rat.intCast_le_intCast.mpr hq_le; grind
    unfold rabs; split <;> grind
  · split
    · -- 7 < qRoundEven(eta * 15) => clamped to 7
      have hq_ge : 8 ≤ qRoundEven (eta * 15) := by omega
      have hq_r : (8 : Rat) ≤ (qRoundEven (eta * 15) : Rat) := by
        have := Rat.intCast_le_intCast.mpr hq_ge; grind
      unfold rabs; split <;> grind
    · unfold rabs; split <;> grind

theorem qEf4C15_zero : qEf4C15 0 = 0 := by
  unfold qEf4C15
  have h0 : (0 : Rat) * 15 = ((0 : Int) : Rat) := by grind
  rw [h0, qRoundEven_int 0]
  unfold clampInt; grind

/-! ## Section 2: Theorem 2.1 — Exact Telescoping Identities & Non-Asymptotic Worst-Case Bounds -/

/-- Model I (Pre-Transition, `gdn_kernels.py`): Exact one-step error identity. -/
theorem model1_step_identity (A B gamma S_prev S_load_prev X_t e_t : Rat) :
    let S_t := A * S_prev + B
    let U_t := A * S_load_prev + B
    let eta_t := U_t - X_t
    let zeta_t := eta_t - e_t
    let S_load_t := X_t + gamma * e_t
    (S_load_t - S_t) = A * (S_load_prev - S_prev) - (1 - gamma) * eta_t - gamma * zeta_t := by
  dsimp only; grind

/-- Abstract scalar unrolling lemma for `|d_{n+1}| ≤ g |d_n| + C`. -/
theorem contraction_unroll_bound (g C : Rat) (hg0 : 0 ≤ g) (hg1 : g < 1)
    (d : Nat → Rat) (hstep : ∀ n, rabs (d (n + 1)) ≤ g * rabs (d n) + C) :
    ∀ n, rabs (d n) ≤ rpow g n * rabs (d 0) + ((1 - rpow g n) / (1 - g)) * C := by
  intro n
  have h1mg_ne : 1 - g ≠ 0 := by grind
  induction n with
  | zero => unfold rpow; grind
  | succ k ih =>
    have hs := hstep k
    have hmul : g * rabs (d k) ≤ g * (rpow g k * rabs (d 0) + ((1 - rpow g k) / (1 - g)) * C) :=
      Rat.mul_le_mul_of_nonneg_left ih hg0
    have hgeom := geom_step g k h1mg_ne
    have hcomb :
        g * (rpow g k * rabs (d 0) + ((1 - rpow g k) / (1 - g)) * C) + C =
        rpow g (k + 1) * rabs (d 0) + ((1 - rpow g (k + 1)) / (1 - g)) * C := by
      have hgs : g * ((1 - rpow g k) / (1 - g)) * C + C =
          (g * ((1 - rpow g k) / (1 - g)) + 1) * C := by grind
      rw [Rat.mul_add, ← Rat.mul_assoc, Rat.add_assoc, ← Rat.mul_assoc, hgs, hgeom]; rfl
    grind

/-- Theorem 2.1(a): Model I non-asymptotic worst-case bound under time-varying scalar `|A_n| ≤ g < 1`
    and fixed uniform quantization bounds `ε_b, ε_ef`. -/
theorem model1_unrolled_bound (g gamma eps_b eps_ef : Rat)
    (hg0 : 0 ≤ g) (hg1 : g < 1)
    (A B S_star X e : Nat → Rat)
    (hS : ∀ n, S_star (n + 1) = A n * S_star n + B n)
    (hA : ∀ n, rabs (A n) ≤ g)
    (hEta : ∀ n, rabs ((A n * (X n + gamma * e n) + B n) - X (n + 1)) ≤ eps_b)
    (hZeta : ∀ n, rabs (((A n * (X n + gamma * e n) + B n) - X (n + 1)) - e (n + 1)) ≤ eps_ef) :
    ∀ n, rabs ((X n + gamma * e n) - S_star n) ≤
      rpow g n * rabs ((X 0 + gamma * e 0) - S_star 0) +
      ((1 - rpow g n) / (1 - g)) * (rabs (1 - gamma) * eps_b + rabs gamma * eps_ef) := by
  apply contraction_unroll_bound g (rabs (1 - gamma) * eps_b + rabs gamma * eps_ef) hg0 hg1
    (fun n => (X n + gamma * e n) - S_star n)
  intro n
  have hid := model1_step_identity (A n) (B n) gamma (S_star n) (X n + gamma * e n) (X (n + 1)) (e (n + 1))
  dsimp only at hid
  rw [hS n, hid]
  let d_n := (X n + gamma * e n) - S_star n
  let eta := (A n * (X n + gamma * e n) + B n) - X (n + 1)
  let zeta := eta - e (n + 1)
  have htri1 : rabs (A n * d_n - (1 - gamma) * eta - gamma * zeta) ≤
      rabs (A n * d_n - (1 - gamma) * eta) + rabs (gamma * zeta) := rabs_sub_le _ _
  have htri2 : rabs (A n * d_n - (1 - gamma) * eta) ≤
      rabs (A n * d_n) + rabs ((1 - gamma) * eta) := rabs_sub_le _ _
  have h1 : rabs (A n * d_n) ≤ g * rabs d_n := by
    rw [rabs_mul]; exact Rat.mul_le_mul_of_nonneg_right (hA n) (rabs_nonneg d_n)
  have h2 : rabs ((1 - gamma) * eta) ≤ rabs (1 - gamma) * eps_b := by
    rw [rabs_mul]; exact Rat.mul_le_mul_of_nonneg_left (hEta n) (rabs_nonneg _)
  have h3 : rabs (gamma * zeta) ≤ rabs gamma * eps_ef := by
    rw [rabs_mul]; exact Rat.mul_le_mul_of_nonneg_left (hZeta n) (rabs_nonneg _)
  grind

/-- Theorem 2.1(b): Model I worst-case bound surrogate `|1 - γ| ε_b + |γ| ε_ef` is uniquely minimized at `γ⋆ = 1`. -/
theorem model1_minimax_gamma_star (eps_b eps_ef gamma : Rat)
    (hef0 : 0 ≤ eps_ef) (hlt : eps_ef < eps_b) :
    let F := fun gam => rabs (1 - gam) * eps_b + rabs gam * eps_ef
    F 1 ≤ F gamma ∧ (gamma ≠ 1 → F 1 < F gamma) := by
  dsimp only
  have hF1 : rabs (1 - (1 : Rat)) * eps_b + rabs (1 : Rat) * eps_ef = eps_ef := by
    unfold rabs; grind
  rw [hF1]
  by_cases h0 : gamma < 0
  · have h1 : rabs (1 - gamma) = 1 - gamma := rabs_eq_self (by grind)
    have h2 : rabs gamma = -gamma := rabs_eq_neg (by grind)
    rw [h1, h2]
    have hstep1 : 0 ≤ (-gamma) * eps_b := Rat.mul_nonneg (by grind) (by grind)
    have hstep2 : 0 ≤ (-gamma) * eps_ef := Rat.mul_nonneg (by grind) hef0
    have hne : eps_ef < (1 - gamma) * eps_b + (-gamma) * eps_ef := by
      have : (1 - gamma) * eps_b = eps_b + (-gamma) * eps_b := by grind
      grind
    exact ⟨by grind, fun _ => hne⟩
  · by_cases h1 : gamma ≤ 1
    · have ha : rabs (1 - gamma) = 1 - gamma := rabs_eq_self (by grind)
      have hb : rabs gamma = gamma := rabs_eq_self (by grind)
      rw [ha, hb]
      have hdiff : (1 - gamma) * eps_b + gamma * eps_ef - eps_ef = (1 - gamma) * (eps_b - eps_ef) := by grind
      have hnn : 0 ≤ (1 - gamma) * (eps_b - eps_ef) := Rat.mul_nonneg (by grind) (by grind)
      refine ⟨by grind, fun hne => ?_⟩
      have hpos : 0 < (1 - gamma) * (eps_b - eps_ef) := Rat.mul_pos (by grind) (by grind)
      grind
    · have ha : rabs (1 - gamma) = gamma - 1 := by rw [rabs_eq_neg (by grind)]; grind
      have hb : rabs gamma = gamma := rabs_eq_self (by grind)
      rw [ha, hb]
      have hdiff : (gamma - 1) * eps_b + gamma * eps_ef - eps_ef = (gamma - 1) * (eps_b + eps_ef) := by grind
      have hpos : 0 < (gamma - 1) * (eps_b + eps_ef) := Rat.mul_pos (by grind) (by grind)
      exact ⟨by grind, fun _ => by grind⟩

/-- Model II (Post-Transition ΣΔ): Exact scalar telescoping error identity. -/
theorem model2_telescoping_identity (A B gamma S_prev X_prev e_prev eta_prev X_t : Rat) :
    let S_t := A * S_prev + B
    let U_t := A * X_prev + B + gamma * e_prev
    let zeta_prev := eta_prev - e_prev
    let xi_prev := (X_prev - S_prev) + eta_prev
    let xi_t := U_t - S_t
    let eta_t := U_t - X_t
    xi_t = A * xi_prev + (gamma - A) * eta_prev - gamma * zeta_prev ∧
    (X_t - S_t) = xi_t - eta_t := by
  dsimp only; constructor <;> grind

structure Vec2 where
  x1 : Rat
  x2 : Rat
  deriving DecidableEq, Repr

structure Mat2 where
  a11 : Rat
  a12 : Rat
  a21 : Rat
  a22 : Rat
  deriving DecidableEq, Repr

def Mat2.mulVec (M : Mat2) (v : Vec2) : Vec2 :=
  ⟨M.a11 * v.x1 + M.a12 * v.x2, M.a21 * v.x1 + M.a22 * v.x2⟩

def Mat2.transpose (M : Mat2) : Mat2 :=
  ⟨M.a11, M.a21, M.a12, M.a22⟩

def Mat2.mul (A B : Mat2) : Mat2 :=
  ⟨A.a11 * B.a11 + A.a12 * B.a21, A.a11 * B.a12 + A.a12 * B.a22,
   A.a21 * B.a11 + A.a22 * B.a21, A.a21 * B.a12 + A.a22 * B.a22⟩

def Mat2.trace (M : Mat2) : Rat := M.a11 + M.a22

def Vec2.add (u v : Vec2) : Vec2 := ⟨u.x1 + v.x1, u.x2 + v.x2⟩
def Vec2.sub (u v : Vec2) : Vec2 := ⟨u.x1 - v.x1, u.x2 - v.x2⟩
def Vec2.smul (c : Rat) (v : Vec2) : Vec2 := ⟨c * v.x1, c * v.x2⟩
def Vec2.dot (u v : Vec2) : Rat := u.x1 * v.x1 + u.x2 * v.x2

def Mat2.scaleSub (gamma : Rat) (M : Mat2) : Mat2 :=
  ⟨gamma - M.a11, -M.a12, -M.a21, gamma - M.a22⟩

/-- Theorem 2.1(c): Exact 2×2 matrix non-normal telescoping identity for Model II. -/
theorem model2_telescoping_2x2_identity
    (A : Mat2) (B S_prev X_prev e_prev eta_prev X_t : Vec2) (gamma : Rat) :
    let S_t := Vec2.add (A.mulVec S_prev) B
    let U_t := Vec2.add (Vec2.add (A.mulVec X_prev) B) (Vec2.smul gamma e_prev)
    let zeta_prev := Vec2.sub eta_prev e_prev
    let xi_prev := Vec2.add (Vec2.sub X_prev S_prev) eta_prev
    let xi_t := Vec2.sub U_t S_t
    let eta_t := Vec2.sub U_t X_t
    xi_t = Vec2.sub (Vec2.add (A.mulVec xi_prev) ((Mat2.scaleSub gamma A).mulVec eta_prev))
                    (Vec2.smul gamma zeta_prev) ∧
    Vec2.sub X_t S_t = Vec2.sub xi_t eta_t := by
  dsimp only [Mat2.mulVec, Vec2.add, Vec2.sub, Vec2.smul, Mat2.scaleSub]
  constructor
  · congr 1 <;> grind
  · congr 1 <;> grind

/-- Theorem 2.1(d): Model II non-asymptotic worst-case bound under constant scalar `0 ≤ g < 1`. -/
theorem model2_unrolled_bound (g gamma eps_b eps_ef : Rat)
    (hg0 : 0 ≤ g) (hg1 : g < 1)
    (B S_star X e eta : Nat → Rat)
    (hS : ∀ n, S_star (n + 1) = g * S_star n + B n)
    (hU : ∀ n, X (n + 1) + eta (n + 1) = g * X n + B n + gamma * e n)
    (hEta : ∀ n, rabs (eta n) ≤ eps_b)
    (hZeta : ∀ n, rabs (eta n - e n) ≤ eps_ef) :
    ∀ n,
      rabs ((X n - S_star n) + eta n) ≤
        rpow g n * rabs ((X 0 - S_star 0) + eta 0) +
        ((1 - rpow g n) / (1 - g)) * (rabs (gamma - g) * eps_b + rabs gamma * eps_ef) ∧
      rabs (X n - S_star n) ≤
        rpow g n * rabs ((X 0 - S_star 0) + eta 0) +
        ((1 - rpow g n) / (1 - g)) * (rabs (gamma - g) * eps_b + rabs gamma * eps_ef) + eps_b := by
  have hxi : ∀ n, rabs ((X n - S_star n) + eta n) ≤
      rpow g n * rabs ((X 0 - S_star 0) + eta 0) +
      ((1 - rpow g n) / (1 - g)) * (rabs (gamma - g) * eps_b + rabs gamma * eps_ef) := by
    apply contraction_unroll_bound g (rabs (gamma - g) * eps_b + rabs gamma * eps_ef) hg0 hg1
      (fun n => (X n - S_star n) + eta n)
    intro n
    have hstep_eq : (X (n + 1) - S_star (n + 1)) + eta (n + 1) =
        g * ((X n - S_star n) + eta n) + (gamma - g) * eta n - gamma * (eta n - e n) := by
      have h1 := hS n; have h2 := hU n; grind
    rw [hstep_eq]
    have htri1 := rabs_sub_le (g * ((X n - S_star n) + eta n) + (gamma - g) * eta n) (gamma * (eta n - e n))
    have htri2 := rabs_add_le (g * ((X n - S_star n) + eta n)) ((gamma - g) * eta n)
    have h1 : rabs (g * ((X n - S_star n) + eta n)) = g * rabs ((X n - S_star n) + eta n) := by
      rw [rabs_mul, rabs_eq_self hg0]
    have h2 : rabs ((gamma - g) * eta n) ≤ rabs (gamma - g) * eps_b := by
      rw [rabs_mul]; exact Rat.mul_le_mul_of_nonneg_left (hEta n) (rabs_nonneg _)
    have h3 : rabs (gamma * (eta n - e n)) ≤ rabs gamma * eps_ef := by
      rw [rabs_mul]; exact Rat.mul_le_mul_of_nonneg_left (hZeta n) (rabs_nonneg _)
    grind
  intro n
  refine ⟨hxi n, ?_⟩
  have hsplit : X n - S_star n = ((X n - S_star n) + eta n) - eta n := by grind
  rw [hsplit]
  have htri := rabs_sub_le ((X n - S_star n) + eta n) (eta n)
  have h1 := hxi n; have h2 := hEta n; grind

/-- Theorem 2.1(e): Model II scalar worst-case bound surrogate `|γ - g| ε_b + |γ| ε_ef`
    is uniquely minimized at `γ⋆(g) = g` for `0 ≤ g < 1`. -/
theorem model2_minimax_gamma_star (g eps_b eps_ef gamma : Rat)
    (hg0 : 0 ≤ g) (hg1 : g < 1) (hef0 : 0 ≤ eps_ef) (hlt : eps_ef < eps_b) :
    let F := fun gam => rabs (gam - g) * eps_b + rabs gam * eps_ef
    F g ≤ F gamma ∧
    (gamma ≠ g → F g < F gamma) ∧
    F 0 - F g = g * (eps_b - eps_ef) ∧
    F 1 - F g = (1 - g) * (eps_b + eps_ef) := by
  dsimp only
  have hFg : rabs (g - g) * eps_b + rabs g * eps_ef = g * eps_ef := by
    rw [rabs_eq_self hg0]; unfold rabs; grind
  have hF0 : rabs ((0 : Rat) - g) * eps_b + rabs (0 : Rat) * eps_ef = g * eps_b := by
    have h1 : rabs ((0 : Rat) - g) = g := by rw [rabs_eq_neg (by grind)]; grind
    have h2 : rabs (0 : Rat) = 0 := by unfold rabs; grind
    rw [h1, h2]; grind
  have hF1 : rabs ((1 : Rat) - g) * eps_b + rabs (1 : Rat) * eps_ef = (1 - g) * eps_b + eps_ef := by
    have h1 : rabs ((1 : Rat) - g) = 1 - g := rabs_eq_self (by grind)
    have h2 : rabs (1 : Rat) = 1 := rabs_eq_self (by grind)
    rw [h1, h2]; grind
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hFg]
    by_cases hneg : gamma < 0
    · have h1 : rabs (gamma - g) = g - gamma := by rw [rabs_eq_neg (by grind)]; grind
      have h2 : rabs gamma = -gamma := rabs_eq_neg (by grind)
      rw [h1, h2]
      have hpos1 : 0 ≤ g * (eps_b - eps_ef) := Rat.mul_nonneg hg0 (by grind)
      have hpos2 : 0 ≤ (-gamma) * (eps_b + eps_ef) := Rat.mul_nonneg (by grind) (by grind)
      grind
    · by_cases hle : gamma ≤ g
      · have h1 : rabs (gamma - g) = g - gamma := by rw [rabs_eq_neg (by grind)]; grind
        have h2 : rabs gamma = gamma := rabs_eq_self (by grind)
        rw [h1, h2]
        have hpos : 0 ≤ (g - gamma) * (eps_b - eps_ef) := Rat.mul_nonneg (by grind) (by grind)
        grind
      · have h1 : rabs (gamma - g) = gamma - g := rabs_eq_self (by grind)
        have h2 : rabs gamma = gamma := rabs_eq_self (by grind)
        rw [h1, h2]
        have hpos : 0 ≤ (gamma - g) * (eps_b + eps_ef) := Rat.mul_nonneg (by grind) (by grind)
        grind
  · intro hne
    rw [hFg]
    by_cases hneg : gamma < 0
    · have h1 : rabs (gamma - g) = g - gamma := by rw [rabs_eq_neg (by grind)]; grind
      have h2 : rabs gamma = -gamma := rabs_eq_neg (by grind)
      rw [h1, h2]
      have hpos1 : 0 ≤ g * (eps_b - eps_ef) := Rat.mul_nonneg hg0 (by grind)
      have hpos2 : 0 < (-gamma) * (eps_b + eps_ef) := Rat.mul_pos (by grind) (by grind)
      grind
    · by_cases hle : gamma ≤ g
      · have h1 : rabs (gamma - g) = g - gamma := by rw [rabs_eq_neg (by grind)]; grind
        have h2 : rabs gamma = gamma := rabs_eq_self (by grind)
        rw [h1, h2]
        have hpos : 0 < (g - gamma) * (eps_b - eps_ef) := Rat.mul_pos (by grind) (by grind)
        grind
      · have h1 : rabs (gamma - g) = gamma - g := rabs_eq_self (by grind)
        have h2 : rabs gamma = gamma := rabs_eq_self (by grind)
        rw [h1, h2]
        have hpos : 0 < (gamma - g) * (eps_b + eps_ef) := Rat.mul_pos (by grind) (by grind)
        grind
  · rw [hF0, hFg]; grind
  · rw [hF1, hFg]; grind

/-! ## Section 3: Theorem 2.2 — Exact Piecewise Moments, Steady-State Loewner PSD Dominance & Lyapunov `γ_SS,II⋆` -/

theorem quadratic_unique_min (a b c gamma : Rat) (ha : 0 < a) :
    let q := fun x => a * x * x - 2 * b * x + c
    let x_star := b / a
    q gamma - q x_star = a * (gamma - x_star) * (gamma - x_star) ∧
    q x_star ≤ q gamma ∧
    (gamma ≠ x_star → q x_star < q gamma) := by
  dsimp only
  have ha_ne : a ≠ 0 := by grind
  have hmul : a * (b / a) = b := by
    rw [Rat.mul_comm, rat_mul_div_cancel_of_ne_zero _ _ ha_ne]
  have hid : (a * gamma * gamma - 2 * b * gamma + c) -
      (a * (b / a) * (b / a) - 2 * b * (b / a) + c) =
      a * (gamma - b / a) * (gamma - b / a) := by
    have h1 : a * (gamma - b / a) * (gamma - b / a) =
        a * gamma * gamma - 2 * (a * (b / a)) * gamma + (a * (b / a)) * (b / a) := by grind
    rw [h1, hmul]; grind
  refine ⟨hid, ?_, ?_⟩
  · have hsq : 0 ≤ (gamma - b / a) * (gamma - b / a) := sq_nonneg _
    have hnn : 0 ≤ a * ((gamma - b / a) * (gamma - b / a)) := Rat.mul_nonneg (by grind) hsq
    grind
  · intro hne
    have hdiff : gamma - b / a ≠ 0 := by grind
    have hsq : 0 < (gamma - b / a) * (gamma - b / a) := sq_pos_of_ne_zero hdiff
    have hpos : 0 < a * ((gamma - b / a) * (gamma - b / a)) := Rat.mul_pos ha hsq
    grind

/-- Exact piecewise-polynomial integration of `(mass, E[e^2], E[eta * e])` over cell list `(a, b, e_val)`
    partitioning `[-1/2, 1/2]` under `Uniform[-1/2, 1/2]` (using exact antiderivatives `b - a` and `(b² - a²)/2`). -/
def piecewiseMoments : List (Rat × Rat × Rat) → Rat × Rat × Rat
  | [] => (0, 0, 0)
  | (a, b, e) :: rest =>
    let (m, ve, ce) := piecewiseMoments rest
    (m + (b - a), ve + e * e * (b - a), ce + e * ((b * b - a * a) / 2))

def uniformOddCell (denom : Rat) (k : Int) : Rat × Rat × Rat :=
  let lo := (2 * (k : Rat) - 1) / (2 * denom)
  let hi := (2 * (k : Rat) + 1) / (2 * denom)
  let a := if lo < -((1 : Rat) / 2) then -((1 : Rat) / 2) else lo
  let b := if (1 : Rat) / 2 < hi then (1 : Rat) / 2 else hi
  (a, b, (k : Rat) / denom)

def uniformOddCells (M : Nat) (denom : Rat) : List (Rat × Rat × Rat) :=
  let ks : List Int := (List.range (2 * M + 1)).map (fun (i : Nat) => (i : Int) - (M : Int))
  ks.map (uniformOddCell denom)

private theorem cell_interior (denom : Rat) (k : Int)
    (hlo : ¬ ((2 * (k : Rat) - 1) / (2 * denom) < -((1 : Rat) / 2)))
    (hhi : ¬ ((1 : Rat) / 2 < (2 * (k : Rat) + 1) / (2 * denom))) :
    uniformOddCell denom k =
      ((2 * (k : Rat) - 1) / (2 * denom), (2 * (k : Rat) + 1) / (2 * denom), (k : Rat) / denom) := by
  unfold uniformOddCell; dsimp only; simp only [hlo, hhi, ↓reduceIte]

private theorem cell_left_clip (denom : Rat) (k : Int)
    (hlo : (2 * (k : Rat) - 1) / (2 * denom) < -((1 : Rat) / 2))
    (hhi : ¬ ((1 : Rat) / 2 < (2 * (k : Rat) + 1) / (2 * denom))) :
    uniformOddCell denom k =
      (-((1 : Rat) / 2), (2 * (k : Rat) + 1) / (2 * denom), (k : Rat) / denom) := by
  unfold uniformOddCell; dsimp only; simp only [hlo, hhi, ↓reduceIte]

private theorem cell_right_clip (denom : Rat) (k : Int)
    (hlo : ¬ ((2 * (k : Rat) - 1) / (2 * denom) < -((1 : Rat) / 2)))
    (hhi : (1 : Rat) / 2 < (2 * (k : Rat) + 1) / (2 * denom)) :
    uniformOddCell denom k =
      ((2 * (k : Rat) - 1) / (2 * denom), (1 : Rat) / 2, (k : Rat) / denom) := by
  unfold uniformOddCell; dsimp only; simp only [hlo, hhi, ↓reduceIte]

private theorem moments_14 :
    piecewiseMoments (uniformOddCells 7 14) = (1, (33 : Rat) / 392, (131 : Rat) / 1568) := by
  have hcells : uniformOddCells 7 14 =
      [uniformOddCell 14 (-7), uniformOddCell 14 (-6), uniformOddCell 14 (-5),
       uniformOddCell 14 (-4), uniformOddCell 14 (-3), uniformOddCell 14 (-2),
       uniformOddCell 14 (-1), uniformOddCell 14 0, uniformOddCell 14 1,
       uniformOddCell 14 2, uniformOddCell 14 3, uniformOddCell 14 4,
       uniformOddCell 14 5, uniformOddCell 14 6, uniformOddCell 14 7] := by rfl
  rw [hcells]
  rw [cell_left_clip 14 (-7) (by grind) (by grind),
      cell_interior 14 (-6) (by grind) (by grind),
      cell_interior 14 (-5) (by grind) (by grind),
      cell_interior 14 (-4) (by grind) (by grind),
      cell_interior 14 (-3) (by grind) (by grind),
      cell_interior 14 (-2) (by grind) (by grind),
      cell_interior 14 (-1) (by grind) (by grind),
      cell_interior 14 0 (by grind) (by grind),
      cell_interior 14 1 (by grind) (by grind),
      cell_interior 14 2 (by grind) (by grind),
      cell_interior 14 3 (by grind) (by grind),
      cell_interior 14 4 (by grind) (by grind),
      cell_interior 14 5 (by grind) (by grind),
      cell_interior 14 6 (by grind) (by grind),
      cell_right_clip 14 7 (by grind) (by grind)]
  dsimp only [piecewiseMoments]
  refine Prod.ext (by grind) (Prod.ext (by grind) (by grind))

private theorem moments_15 :
    piecewiseMoments (uniformOddCells 7 15) = (1, (56 : Rat) / 675, (56 : Rat) / 675) := by
  have hcells : uniformOddCells 7 15 =
      [uniformOddCell 15 (-7), uniformOddCell 15 (-6), uniformOddCell 15 (-5),
       uniformOddCell 15 (-4), uniformOddCell 15 (-3), uniformOddCell 15 (-2),
       uniformOddCell 15 (-1), uniformOddCell 15 0, uniformOddCell 15 1,
       uniformOddCell 15 2, uniformOddCell 15 3, uniformOddCell 15 4,
       uniformOddCell 15 5, uniformOddCell 15 6, uniformOddCell 15 7] := by rfl
  rw [hcells]
  rw [cell_interior 15 (-7) (by grind) (by grind),
      cell_interior 15 (-6) (by grind) (by grind),
      cell_interior 15 (-5) (by grind) (by grind),
      cell_interior 15 (-4) (by grind) (by grind),
      cell_interior 15 (-3) (by grind) (by grind),
      cell_interior 15 (-2) (by grind) (by grind),
      cell_interior 15 (-1) (by grind) (by grind),
      cell_interior 15 0 (by grind) (by grind),
      cell_interior 15 1 (by grind) (by grind),
      cell_interior 15 2 (by grind) (by grind),
      cell_interior 15 3 (by grind) (by grind),
      cell_interior 15 4 (by grind) (by grind),
      cell_interior 15 5 (by grind) (by grind),
      cell_interior 15 6 (by grind) (by grind),
      cell_interior 15 7 (by grind) (by grind)]
  dsimp only [piecewiseMoments]
  refine Prod.ext (by grind) (Prod.ext (by grind) (by grind))

/-- Theorem 2.2(a): Exact rational cell-antiderivative moments over explicit lists `uniformOddCells 7 14`
    and `uniformOddCells 7 15` (no Mathlib measure theory or formal open-interior bridge to `qEf4Even`/`qEf4C15`):
    - Shipped `/14` cell list: `Var(e) = 33/392`, `Cov(η, e) = 131/1568`, `α_ef = 131/132`, `Cov(η, ζ) = -1/4704 ≠ 0`.
    - Centered `/15` cell list: `Var(e) = 56/675`, `Cov(η, e) = 56/675`, `α_ef = 1`, `MSE_15(1) = 1/2700`.
    - Strict MSE hierarchy: `MSE_15(1) < MSE_14(131/132) < MSE_14(1) < MSE_14(95/100)`.
    (Open-interior equivalence with `qEf4Even`/`qEf4C15` up to measure-0 half-grid boundaries holds externally.) -/
theorem exact_piecewise_ef4_moments_and_hierarchy :
    let m14 := piecewiseMoments (uniformOddCells 7 14)
    let m15 := piecewiseMoments (uniformOddCells 7 15)
    let var_eta : Rat := 1 / 12
    let mse14 := fun gam => m14.2.1 * gam * gam - 2 * m14.2.2 * gam + var_eta
    let mse15 := fun gam => m15.2.1 * gam * gam - 2 * m15.2.2 * gam + var_eta
    -- Shipped /14 exact integrals
    m14.1 = 1 ∧
    m14.2.1 = (33 : Rat) / 392 ∧
    m14.2.2 = (131 : Rat) / 1568 ∧
    m14.2.2 / m14.2.1 = (131 : Rat) / 132 ∧
    var_eta - m14.2.2 = -((1 : Rat) / 4704) ∧
    -- Centered /15 exact integrals
    m15.1 = 1 ∧
    m15.2.1 = (56 : Rat) / 675 ∧
    m15.2.2 = (56 : Rat) / 675 ∧
    m15.2.2 / m15.2.1 = 1 ∧
    mse15 1 = (1 : Rat) / 2700 ∧
    -- Strict MSE ordering
    mse15 1 < mse14 (131 / 132) ∧
    mse14 (131 / 132) < mse14 1 ∧
    mse14 1 < mse14 (95 / 100) := by
  dsimp only
  rw [moments_14, moments_15]
  refine ⟨rfl, rfl, rfl, by grind, by grind,
          rfl, rfl, rfl, by grind, by grind,
          by grind, by grind, by grind⟩

/-- Theorem 2.2(b): Exact 2×2 Loewner PSD Pre-vs-Post Architectural Dominance Factorization.
    For ANY 2×2 rational matrix `A`, ANY scalar `γ`, ANY vector `v ∈ ℚ²`, and `σ_e² > 0`
    (`α = ρ / σ_e²`, `σ_eff² = σ_b² - ρ² / σ_e²`):
      `vᵀ (Q_II(γ) - Q_I(α)) v = σ_e² · ‖(α A - γ I)ᵀ v‖₂² ≥ 0`,
    strictly positive whenever `(α A - γ I)ᵀ v ≠ 0` (nonzero PSD / strictly larger trace unless `α A = γ I`).
    Thus `Q_II(γ) ⪰ Q_I(α)` in 2×2 Loewner order; informally, with congruence (`lyapunov_trace_duality_2x2`),
    for any stable `A` (`ρ(A) < 1`; `D×D` & series convergence outside Lean), `P_II(γ) ⪰ P_I(α)` for every `γ`. -/
theorem pre_vs_post_loewner_psd_2x2 (A : Mat2) (v : Vec2) (sigma_b2 sigma_e2 rho gamma : Rat)
    (he : 0 < sigma_e2) :
    let alpha := rho / sigma_e2
    let sigma_eff2 := sigma_b2 - (rho * rho) / sigma_e2
    -- Quadratic form vᵀ Q_I(α) v = σ_eff² ‖Aᵀ v‖₂²
    let Atv := A.transpose.mulVec v
    let qI := sigma_eff2 * Vec2.dot Atv Atv
    -- Quadratic form vᵀ Q_II(γ) v = σ_b² ‖Aᵀ v‖₂² - 2 ρ γ (vᵀ A v) + σ_e² γ² ‖v‖₂²
    let qII := sigma_b2 * Vec2.dot Atv Atv - 2 * rho * gamma * Vec2.dot v (A.mulVec v) +
               sigma_e2 * gamma * gamma * Vec2.dot v v
    -- Residual vector w = (α A - γ I)ᵀ v = α Aᵀ v - γ v
    let w := Vec2.sub (Vec2.smul alpha Atv) (Vec2.smul gamma v)
    qII - qI = sigma_e2 * Vec2.dot w w ∧
    0 ≤ qII - qI ∧
    ((w.x1 ≠ 0 ∨ w.x2 ≠ 0) → 0 < qII - qI) := by
  dsimp only [Mat2.transpose, Mat2.mulVec, Vec2.dot, Vec2.sub, Vec2.smul]
  have he_ne : sigma_e2 ≠ 0 := by grind
  have h1 : sigma_e2 * (rho / sigma_e2) = rho := by
    rw [Rat.mul_comm, rat_mul_div_cancel_of_ne_zero _ _ he_ne]
  have h2 : sigma_e2 * ((rho / sigma_e2) * (rho / sigma_e2)) = (rho * rho) / sigma_e2 := by
    rw [← Rat.mul_assoc, h1, Rat.div_def]; grind
  have hid :
      (sigma_b2 * ((A.a11 * v.x1 + A.a21 * v.x2) * (A.a11 * v.x1 + A.a21 * v.x2) +
                   (A.a12 * v.x1 + A.a22 * v.x2) * (A.a12 * v.x1 + A.a22 * v.x2)) -
       2 * rho * gamma * (v.x1 * (A.a11 * v.x1 + A.a12 * v.x2) + v.x2 * (A.a21 * v.x1 + A.a22 * v.x2)) +
       sigma_e2 * gamma * gamma * (v.x1 * v.x1 + v.x2 * v.x2)) -
      (sigma_b2 - (rho * rho) / sigma_e2) *
        ((A.a11 * v.x1 + A.a21 * v.x2) * (A.a11 * v.x1 + A.a21 * v.x2) +
         (A.a12 * v.x1 + A.a22 * v.x2) * (A.a12 * v.x1 + A.a22 * v.x2)) =
      sigma_e2 *
        (((rho / sigma_e2) * (A.a11 * v.x1 + A.a21 * v.x2) - gamma * v.x1) *
         ((rho / sigma_e2) * (A.a11 * v.x1 + A.a21 * v.x2) - gamma * v.x1) +
         ((rho / sigma_e2) * (A.a12 * v.x1 + A.a22 * v.x2) - gamma * v.x2) *
         ((rho / sigma_e2) * (A.a12 * v.x1 + A.a22 * v.x2) - gamma * v.x2)) := by
    -- Expand RHS using h1 and h2
    let u1 := A.a11 * v.x1 + A.a21 * v.x2
    let u2 := A.a12 * v.x1 + A.a22 * v.x2
    have hdot : v.x1 * (A.a11 * v.x1 + A.a12 * v.x2) + v.x2 * (A.a21 * v.x1 + A.a22 * v.x2) =
        v.x1 * u1 + v.x2 * u2 := by dsimp only [u1, u2]; grind
    have hrhs :
        sigma_e2 * (((rho / sigma_e2) * u1 - gamma * v.x1) * ((rho / sigma_e2) * u1 - gamma * v.x1) +
                    ((rho / sigma_e2) * u2 - gamma * v.x2) * ((rho / sigma_e2) * u2 - gamma * v.x2)) =
        (sigma_e2 * ((rho / sigma_e2) * (rho / sigma_e2))) * (u1 * u1 + u2 * u2) -
        2 * (sigma_e2 * (rho / sigma_e2)) * gamma * (v.x1 * u1 + v.x2 * u2) +
        sigma_e2 * gamma * gamma * (v.x1 * v.x1 + v.x2 * v.x2) := by grind
    dsimp only [u1, u2] at hrhs hdot
    rw [hrhs, h1, h2, hdot]
    grind
  refine ⟨hid, ?_, ?_⟩
  · rw [hid]
    have s1 := sq_nonneg ((rho / sigma_e2) * (A.a11 * v.x1 + A.a21 * v.x2) - gamma * v.x1)
    have s2 := sq_nonneg ((rho / sigma_e2) * (A.a12 * v.x1 + A.a22 * v.x2) - gamma * v.x2)
    exact Rat.mul_nonneg (by grind) (by grind)
  · intro hne
    rw [hid]
    have s1 := sq_nonneg ((rho / sigma_e2) * (A.a11 * v.x1 + A.a21 * v.x2) - gamma * v.x1)
    have s2 := sq_nonneg ((rho / sigma_e2) * (A.a12 * v.x1 + A.a22 * v.x2) - gamma * v.x2)
    have hpos : 0 < ((rho / sigma_e2) * (A.a11 * v.x1 + A.a21 * v.x2) - gamma * v.x1) *
                    ((rho / sigma_e2) * (A.a11 * v.x1 + A.a21 * v.x2) - gamma * v.x1) +
                    ((rho / sigma_e2) * (A.a12 * v.x1 + A.a22 * v.x2) - gamma * v.x2) *
                    ((rho / sigma_e2) * (A.a12 * v.x1 + A.a22 * v.x2) - gamma * v.x2) := by
      rcases hne with hne1 | hne2
      · have p1 := sq_pos_of_ne_zero hne1; grind
      · have p2 := sq_pos_of_ne_zero hne2; grind
    exact Rat.mul_pos he hpos

def Mat2.add (A B : Mat2) : Mat2 :=
  ⟨A.a11 + B.a11, A.a12 + B.a12, A.a21 + B.a21, A.a22 + B.a22⟩

def Mat2.smul (c : Rat) (A : Mat2) : Mat2 :=
  ⟨c * A.a11, c * A.a12, c * A.a21, c * A.a22⟩

def Mat2.eye : Mat2 := ⟨1, 0, 0, 1⟩

/-- Theorem 2.2(c): Exact 2×2 Algebraic Steady-State Lyapunov Minimizer for Model II on `A : Mat2`.
    Given symmetric `M` (`M.a12 = M.a21`, `tr(M) > 0`; algebraic Lyapunov equation `M = Aᵀ M A + I` is
    coupled via `lyapunov_trace_duality_2x2` without formalizing `D×D` or `ρ(A) < 1` series convergence)
    and innovation covariance `Q_II(γ) = σ_b² A Aᵀ - ρ γ (A + Aᵀ) + σ_e² γ² I`, we prove BOTH:
    (1) `tr(M Q_II(γ)) = σ_e² tr(M) γ² - 2 ρ tr(M A) γ + σ_b² tr(M A Aᵀ)` (using `M = Mᵀ`), and
    (2) `tr(M Q_II(γ))` is uniquely minimized at `γ_SS,II⋆(A, M) = (ρ / σ_e²) · tr(M A) / tr(M)`.
    (Coincides with the one-step innovation minimizer `(ρ / σ_e²) · tr(A) / 2` in particular when `M = c I`,
    e.g., scaled orthogonal `A = g R(θ)`.) -/
theorem model2_lyapunov_ss_gamma_star_2x2 (A M : Mat2) (sigma_b2 sigma_e2 rho gamma : Rat)
    (he : 0 < sigma_e2) (hMsym : M.a12 = M.a21) (hMtr : 0 < M.trace) :
    let Q_II := fun gam =>
      (Mat2.smul sigma_b2 (A.mul A.transpose)).add
        ((Mat2.smul (-(rho * gam)) (A.add A.transpose)).add
          (Mat2.smul (sigma_e2 * gam * gam) Mat2.eye))
    let J_ss := fun gam => (M.mul (Q_II gam)).trace
    let gam_ss := (rho / sigma_e2) * ((M.mul A).trace / M.trace)
    (∀ gam, J_ss gam =
      sigma_e2 * M.trace * gam * gam - 2 * rho * (M.mul A).trace * gam +
      sigma_b2 * (M.mul (A.mul A.transpose)).trace) ∧
    J_ss gam_ss ≤ J_ss gamma ∧
    (gamma ≠ gam_ss → J_ss gam_ss < J_ss gamma) := by
  dsimp only
  have htrace : ∀ gam,
      (M.mul ((Mat2.smul sigma_b2 (A.mul A.transpose)).add
        ((Mat2.smul (-(rho * gam)) (A.add A.transpose)).add
          (Mat2.smul (sigma_e2 * gam * gam) Mat2.eye)))).trace =
      sigma_e2 * M.trace * gam * gam - 2 * rho * (M.mul A).trace * gam +
      sigma_b2 * (M.mul (A.mul A.transpose)).trace := by
    intro gam
    dsimp only [Mat2.mul, Mat2.transpose, Mat2.add, Mat2.smul, Mat2.eye, Mat2.trace]
    grind
  have ha : 0 < sigma_e2 * M.trace := Rat.mul_pos he hMtr
  have hq := quadratic_unique_min (sigma_e2 * M.trace) (rho * (M.mul A).trace)
      (sigma_b2 * (M.mul (A.mul A.transpose)).trace) gamma ha
  dsimp only at hq
  have h_eq : (rho * (M.mul A).trace) / (sigma_e2 * M.trace) = (rho / sigma_e2) * ((M.mul A).trace / M.trace) := by
    have h1 : sigma_e2 ≠ 0 := by grind
    have h2 : M.trace ≠ 0 := by grind
    have h12 : sigma_e2 * M.trace ≠ 0 := by grind
    have hprod : ((rho / sigma_e2) * ((M.mul A).trace / M.trace)) * (sigma_e2 * M.trace) =
        rho * (M.mul A).trace := by
      have ha1 : (rho / sigma_e2) * sigma_e2 = rho := rat_mul_div_cancel_of_ne_zero _ _ h1
      have ha2 : ((M.mul A).trace / M.trace) * M.trace = (M.mul A).trace :=
        rat_mul_div_cancel_of_ne_zero _ _ h2
      have hre : ((rho / sigma_e2) * ((M.mul A).trace / M.trace)) * (sigma_e2 * M.trace) =
          ((rho / sigma_e2) * sigma_e2) * (((M.mul A).trace / M.trace) * M.trace) := by grind
      rw [hre, ha1, ha2]
    rw [← hprod, rat_mul_div_cancel_right _ _ h12]
  rw [h_eq] at hq
  refine ⟨htrace, ?_, ?_⟩
  · rw [htrace, htrace]; have := hq.2.1; grind
  · intro hne; rw [htrace, htrace]; have := hq.2.2 hne; grind

/-- Theorem 2.2(b2): Exact 2×2 Algebraic Lyapunov Trace-Duality & Congruence Preservation.
    (1) For algebraic fixed points `P = A P Aᵀ + Q` and `M = Aᵀ M A + I`, `tr(P) = tr(M Q)`.
    (2) Quadratic congruence preserves PSD: if `∀ w, 0 ≤ wᵀ D w`, then `∀ v, 0 ≤ vᵀ (B D Bᵀ) v`
        (for stable `A`, `ρ(A) < 1`, every finite term `A^k (Q_II - Q_I) (A^k)ᵀ ⪰ 0`; `D×D`/series outside Lean). -/
theorem lyapunov_trace_duality_2x2 (A P Q M B D : Mat2)
    (hP : P = (A.mul (P.mul A.transpose)).add Q)
    (hM : M = ((A.transpose.mul M).mul A).add Mat2.eye)
    (hD : ∀ w : Vec2, 0 ≤ Vec2.dot w (D.mulVec w)) :
    P.trace = (M.mul Q).trace ∧
    ∀ v : Vec2, 0 ≤ Vec2.dot v ((B.mul (D.mul B.transpose)).mulVec v) := by
  constructor
  · have hP11 := congrArg Mat2.a11 hP
    have hP12 := congrArg Mat2.a12 hP
    have hP21 := congrArg Mat2.a21 hP
    have hP22 := congrArg Mat2.a22 hP
    have hM11 := congrArg Mat2.a11 hM
    have hM12 := congrArg Mat2.a12 hM
    have hM21 := congrArg Mat2.a21 hM
    have hM22 := congrArg Mat2.a22 hM
    dsimp only [Mat2.mul, Mat2.transpose, Mat2.add, Mat2.eye, Mat2.trace] at hP11 hP12 hP21 hP22 hM11 hM12 hM21 hM22 ⊢
    grind
  · intro v
    have hcong : Vec2.dot v ((B.mul (D.mul B.transpose)).mulVec v) =
        Vec2.dot (B.transpose.mulVec v) (D.mulVec (B.transpose.mulVec v)) := by
      dsimp only [Mat2.mul, Mat2.transpose, Mat2.mulVec, Vec2.dot]; grind
    rw [hcong]
    exact hD (B.transpose.mulVec v)

/-- Corollary 2.2(d): When `M = c I` (`c > 0`, e.g., scaled orthogonal `A = g R(θ)` where `M = (1/(1-g²)) I`),
    the steady-state Lyapunov minimizer `tr(M A) / tr(M)` collapses identically to `tr(A) / 2`. -/
theorem model2_lyapunov_isotropic_reduction (A : Mat2) (c : Rat) (hc : c ≠ 0) :
    let M : Mat2 := ⟨c, 0, 0, c⟩
    (M.mul A).trace / M.trace = A.trace / 2 := by
  dsimp only [Mat2.mul, Mat2.trace]
  have h2c : c + c ≠ 0 := by grind
  have hprod : ((A.a11 + A.a22) / 2) * (c + c) = c * A.a11 + 0 * A.a21 + (0 * A.a12 + c * A.a22) := by
    have h2 : ((A.a11 + A.a22) / 2) * 2 = A.a11 + A.a22 := rat_mul_div_cancel_of_ne_zero _ 2 (by decide)
    have hre : ((A.a11 + A.a22) / 2) * (c + c) = (((A.a11 + A.a22) / 2) * 2) * c := by grind
    rw [hre, h2]; grind
  rw [← hprod, rat_mul_div_cancel_right _ _ h2c]

/-- Additive-dither / independent-noise reference (`Cov(η, ζ) = 0`, NOT deterministic RTN where `Cov(η, ζ) ≠ 0`). -/
theorem model2_rms_additive_dither_gamma_star (g sb2 sef2 gamma : Rat)
    (hsb : 0 < sb2) (hsef : 0 ≤ sef2) :
    let J := fun gam => (gam - g) * (gam - g) * sb2 + gam * gam * sef2
    let g_star := (g * sb2) / (sb2 + sef2)
    J g_star ≤ J gamma ∧ (gamma ≠ g_star → J g_star < J gamma) := by
  dsimp only
  have ha : 0 < sb2 + sef2 := by grind
  have hq := quadratic_unique_min (sb2 + sef2) (g * sb2) (g * g * sb2) gamma ha
  dsimp only at hq
  have heq : ∀ x, (x - g) * (x - g) * sb2 + x * x * sef2 =
      (sb2 + sef2) * x * x - 2 * (g * sb2) * x + g * g * sb2 := by intro x; grind
  rw [heq ((g * sb2) / (sb2 + sef2)), heq gamma]
  exact ⟨hq.2.1, hq.2.2⟩

/-! ## Section 4: Theorem 2.3 — `γ = 0` Deadband Lock, Exact Deadband Threshold & Mid-Riser vs Symmetric Bit Conservation -/

/-- Theorem 2.3(a): Exact IEEE-754 `qRoundEven` Decay Deadband Threshold & Boundary-Tie Parity Dichotomy.
    For `N > 0` (`N : Int`, extremal grid peak) and `g < 1`:
    (1) Strict deadband (`2 N (1 - g) < 1`): `qRoundEven (g * N) = N` (extremal peak freezes).
    (2) Exact half-ULP tie (`2 N (1 - g) = 1`): `qRoundEven (g * N) = if (N - 1) % 2 = 0 then N - 1 else N`
        — even `N` (`508, 496, 434, 254`) deadbands at the tie, while odd `N` (`127, 381, 465`) escapes!
    (3) Strict escape (`1 < 2 N (1 - g) < 3`): `qRoundEven (g * N) = N - 1`.
    (For idealized `2 N = 2^(b + b_ef)`, `2 N (1 - g) < 1` is `b + b_ef < log₂(1 / (1 - g))`, with NO `+1`!) -/
theorem decay_deadband_exact_threshold (g : Rat) (N : Int) (hN : 0 < N) (hg : g < 1) :
    (2 * (N : Rat) * (1 - g) < 1 → qRoundEven (g * (N : Rat)) = N) ∧
    (2 * (N : Rat) * (1 - g) = 1 →
      qRoundEven (g * (N : Rat)) = if (N - 1) % 2 = 0 then N - 1 else N) ∧
    (1 < 2 * (N : Rat) * (1 - g) ∧ 2 * (N : Rat) * (1 - g) < 3 →
      qRoundEven (g * (N : Rat)) = N - 1) := by
  have hNpos : (0 : Rat) < (N : Rat) := by
    have h1 : (1 : Int) ≤ N := by omega
    have h2 : ((1 : Int) : Rat) ≤ (N : Rat) := Rat.intCast_le_intCast.mpr h1
    grind
  refine ⟨?_, ?_, ?_⟩
  · intro hlt
    have hlo : (N : Rat) - (1 : Rat) / 2 < g * (N : Rat) := by grind
    have hhi : g * (N : Rat) < (N : Rat) + (1 : Rat) / 2 := by
      have h1mg : 0 < (1 - g) * (N : Rat) := Rat.mul_pos (by grind) hNpos
      grind
    exact qRoundEven_unique hlo hhi
  · intro heq
    have hval : g * (N : Rat) = ((N - 1 : Int) : Rat) + (1 : Rat) / 2 := by grind
    rw [hval, qRoundEven_int_add_half (N - 1)]
    have hsub : N - 1 + 1 = N := by omega
    rw [hsub]
  · intro ⟨hgt, hlt⟩
    have hlo : ((N - 1 : Int) : Rat) - (1 : Rat) / 2 < g * (N : Rat) := by grind
    have hhi : g * (N : Rat) < ((N - 1 : Int) : Rat) + (1 : Rat) / 2 := by grind
    exact qRoundEven_unique hlo hhi

/-- Theorem 2.3(b): Total-Bit Conservation under **mid-riser** EF (`2^b_ef` levels):
    `(2^(b-1) - 1) * 2^b_ef = 2^(b + b_ef - 1) - 2^b_ef` strictly favors larger `b`.
    HOWEVER, under **sentinel-preserving symmetric odd EF** (`2^b_ef - 1` or `2(2^(b_ef-1)-1)`),
    the iso-byte ranking at `b + b_ef = 10` **REVERSES** (`int8_ef2 < int6_ef4`). -/
theorem total_bit_midriser_conservation (b b_ef : Nat) (hb : 1 ≤ b) :
    (2 ^ (b - 1) - 1) * 2 ^ b_ef = 2 ^ (b + b_ef - 1) - 2 ^ b_ef := by
  have hsub : b - 1 + b_ef = b + b_ef - 1 := by omega
  have h1 : 2 ^ (b - 1) * 2 ^ b_ef = 2 ^ (b + b_ef - 1) := by rw [← Nat.pow_add, hsub]
  rw [Nat.sub_mul, Nat.one_mul, h1]

theorem total_bit_midriser_vs_symmetric_dichotomy :
    -- Mid-riser EF (2^b_ef): 10b int8_ef2 (508) > int6_ef4 (496); 8b int8_blk32 (127) > int6_ef2 (124) > int4_ef4 (112)
    (2 ^ (8 - 1) - 1) * 2 ^ 2 > (2 ^ (6 - 1) - 1) * 2 ^ 4 ∧
    (2 ^ (8 - 1) - 1) * 2 ^ 0 > (2 ^ (6 - 1) - 1) * 2 ^ 2 ∧
    (2 ^ (6 - 1) - 1) * 2 ^ 2 > (2 ^ (4 - 1) - 1) * 2 ^ 4 ∧
    -- Sentinel-preserving symmetric odd EF (2^b_ef - 1): 10b REVERSES: int8_ef2 (381) < int6_ef4 (465)!
    (2 ^ (8 - 1) - 1) * (2 ^ 2 - 1) < (2 ^ (6 - 1) - 1) * (2 ^ 4 - 1) ∧
    -- Shipped 2M symmetric EF: 10b REVERSES: int8_ef2 (254) < int6_ef4 (434)!
    (2 ^ (8 - 1) - 1) * 2 < (2 ^ (6 - 1) - 1) * 14 := by
  decide

def exactScalarTraj (g c : Rat) : Nat → Rat
  | 0 => 0
  | n + 1 => g * exactScalarTraj g c n + c

def gamma0ScalarTrajEven (g c : Rat) : Nat → Int
  | 0 => 0
  | n + 1 => qRoundEven (g * (gamma0ScalarTrajEven g c n : Rat) + c)

/-- Theorem 2.3(c): Under `γ = 0` (IEEE-754 `qRoundEven`), any constant sub-LSB input `0 < c < 1/2`
    locks `X_t = 0` for all `t : Nat`, while `S_t* = c * (1 - g^t) / (1 - g) → c / (1 - g)`. -/
theorem gamma0_deadband_lock (g c : Rat) (hg1 : g ≠ 1) (hc0 : 0 < c) (hc_half : c < (1 : Rat) / 2) :
    (∀ n, gamma0ScalarTrajEven g c n = 0) ∧
    (∀ n, exactScalarTraj g c n = c * ((1 - rpow g n) / (1 - g))) := by
  constructor
  · intro n
    induction n with
    | zero => rfl
    | succ k ih =>
      simp only [gamma0ScalarTrajEven, ih]
      have harg : g * ((0 : Int) : Rat) + c = c := by grind
      rw [harg]
      exact qRoundEven_small (by grind) hc_half
  · intro n
    have h1mg : 1 - g ≠ 0 := by grind
    induction n with
    | zero => unfold exactScalarTraj rpow; grind
    | succ k ih =>
      simp only [exactScalarTraj, ih]
      have hgeom := geom_step g k h1mg
      have hrewrite : g * (c * ((1 - rpow g k) / (1 - g))) + c =
          c * (g * ((1 - rpow g k) / (1 - g)) + 1) := by grind
      rw [hrewrite, hgeom]

/-! ## Section 5: Theorem 2.4 — Rounding-Mode-Invariant (`precise::rint` + `qRound`) Non-Normal Limit Cycles & Honest High-`g` Boundary -/

def matPow2 (A : Mat2) : Nat → Mat2
  | 0 => ⟨1, 0, 0, 1⟩
  | n + 1 => Mat2.mul A (matPow2 A n)

/-- Exact Jordan power formula: `J(g, α)^n = [[g^n, n α g^{n-1}], [0, g^n]]`. -/
theorem jordan_pow_formula (g alpha : Rat) :
    ∀ n : Nat,
      matPow2 ⟨g, alpha, 0, g⟩ (n + 1) =
        ⟨rpow g (n + 1), ((n + 1 : Nat) : Rat) * alpha * rpow g n, 0, rpow g (n + 1)⟩ := by
  intro n
  induction n with
  | zero => simp only [matPow2, Mat2.mul, rpow]; congr 1 <;> grind
  | succ k ih =>
    simp only [matPow2] at ih ⊢
    rw [ih]
    simp only [Mat2.mul, rpow]; congr 1 <;> grind

structure State2 where
  x1 : Int
  x2 : Int
  e1 : Rat
  e2 : Rat
  deriving DecidableEq, Repr

/-- Parameterized Model II step (arbitrary rounding function `rfn` and residual quantizer `qEf`). -/
def stepM2 (A : Mat2) (gamma : Rat) (rfn : Rat → Int) (qEf : Rat → Rat) (s : State2) : State2 :=
  let u1 := A.a11 * (s.x1 : Rat) + A.a12 * (s.x2 : Rat) + gamma * s.e1
  let u2 := A.a21 * (s.x1 : Rat) + A.a22 * (s.x2 : Rat) + gamma * s.e2
  let nx1 := rfn u1
  let nx2 := rfn u2
  let ne1 := qEf (u1 - (nx1 : Rat))
  let ne2 := qEf (u2 - (nx2 : Rat))
  ⟨nx1, nx2, ne1, ne2⟩

/-- Model I (Pre-Transition, `gdn_kernels.py`) step with zero input (`B_t = 0`). -/
def stepM1 (A : Mat2) (gamma : Rat) (rfn : Rat → Int) (qEf : Rat → Rat) (s : State2) : State2 :=
  let sl1 := (s.x1 : Rat) + gamma * s.e1
  let sl2 := (s.x2 : Rat) + gamma * s.e2
  let u1 := A.a11 * sl1 + A.a12 * sl2
  let u2 := A.a21 * sl1 + A.a22 * sl2
  let nx1 := rfn u1
  let nx2 := rfn u2
  let ne1 := qEf (u1 - (nx1 : Rat))
  let ne2 := qEf (u2 - (nx2 : Rat))
  ⟨nx1, nx2, ne1, ne2⟩

def iterStep (f : State2 → State2) : Nat → State2 → State2
  | 0, s => s
  | n + 1, s => iterStep f n (f s)

theorem iterStep_add (f : State2 → State2) (a b : Nat) (s : State2) :
    iterStep f (a + b) s = iterStep f b (iterStep f a s) := by
  induction a generalizing s with
  | zero => simp [iterStep]
  | succ p ih =>
    have h : p + 1 + b = (p + b) + 1 := by omega
    rw [h]; simp only [iterStep]; exact ih (f s)

/-- Concrete exact evaluations of `qRoundEven` and `qRound` at `±3/2` (BOTH give `±2`!). -/
theorem qRoundEven_three_halves : qRoundEven ((3 : Rat) / 2) = 2 := by
  unfold qRoundEven
  have hf : ((3 : Rat) / 2).floor = 1 := rat_floor_eq_of_bounds (by grind) (by grind)
  simp only [hf]
  have h1 : ¬ ((3 : Rat) / 2 - ((1 : Int) : Rat) < (1 : Rat) / 2) := by grind
  have h2 : ¬ ((1 : Rat) / 2 < (3 : Rat) / 2 - ((1 : Int) : Rat)) := by grind
  simp only [h1, h2, ↓reduceIte]; decide

theorem qRoundEven_neg_three_halves : qRoundEven (-((3 : Rat) / 2)) = -2 := by
  unfold qRoundEven
  have hf : (-((3 : Rat) / 2)).floor = -2 := rat_floor_eq_of_bounds (by grind) (by grind)
  simp only [hf]
  have h1 : ¬ (-((3 : Rat) / 2) - ((-2 : Int) : Rat) < (1 : Rat) / 2) := by grind
  have h2 : ¬ ((1 : Rat) / 2 < -((3 : Rat) / 2) - ((-2 : Int) : Rat)) := by grind
  simp only [h1, h2, ↓reduceIte]; decide

theorem qRound_three_halves : qRound ((3 : Rat) / 2) = 2 := by
  unfold qRound
  have h0 : (0 : Rat) ≤ (3 : Rat) / 2 := by grind
  simp only [h0, ↓reduceIte]
  have h1 : (3 : Rat) / 2 + (1 : Rat) / 2 = ((2 : Int) : Rat) := by grind
  rw [h1, Rat.floor_intCast]

theorem qRound_neg_three_halves : qRound (-((3 : Rat) / 2)) = -2 := by
  unfold qRound
  have h0 : ¬ ((0 : Rat) ≤ -((3 : Rat) / 2)) := by grind
  simp only [h0, ↓reduceIte]
  have h1 : -(-((3 : Rat) / 2)) + (1 : Rat) / 2 = ((2 : Int) : Rat) := by grind
  rw [h1, Rat.floor_intCast]

theorem qRoundEven_half : qRoundEven ((1 : Rat) / 2) = 0 := by
  unfold qRoundEven
  have hf : ((1 : Rat) / 2).floor = 0 := rat_floor_eq_of_bounds (by grind) (by grind)
  simp only [hf]
  have h1 : ¬ ((1 : Rat) / 2 - ((0 : Int) : Rat) < (1 : Rat) / 2) := by grind
  have h2 : ¬ ((1 : Rat) / 2 < (1 : Rat) / 2 - ((0 : Int) : Rat)) := by grind
  simp only [h1, h2, ↓reduceIte]; decide

theorem qRoundEven_neg_half : qRoundEven (-((1 : Rat) / 2)) = 0 := by
  unfold qRoundEven
  have hf : (-((1 : Rat) / 2)).floor = -1 := rat_floor_eq_of_bounds (by grind) (by grind)
  simp only [hf]
  have h1 : ¬ (-((1 : Rat) / 2) - ((-1 : Int) : Rat) < (1 : Rat) / 2) := by grind
  have h2 : ¬ ((1 : Rat) / 2 < -((1 : Rat) / 2) - ((-1 : Int) : Rat)) := by grind
  simp only [h1, h2, ↓reduceIte]; decide

theorem qEf4Even_eval (eta : Rat) (k : Int) (hklo : -7 ≤ k) (hkhi : k ≤ 7)
    (hr : qRoundEven (eta * 14) = k) : qEf4Even eta = (k : Rat) / 14 := by
  unfold qEf4Even; rw [hr]
  have hcl : clampInt k (-7) 7 = k := by
    unfold clampInt; split
    · omega
    · split
      · omega
      · rfl
  rw [hcl]

theorem qEf4Away_eval (eta : Rat) (k : Int) (hklo : -7 ≤ k) (hkhi : k ≤ 7)
    (hr : qRound (eta * 14) = k) : qEf4Away eta = (k : Rat) / 14 := by
  unfold qEf4Away; rw [hr]
  have hcl : clampInt k (-7) 7 = k := by
    unfold clampInt; split
    · omega
    · split
      · omega
      · rfl
  rw [hcl]

/-- Theorem 2.4(a) — Rounding-Mode-Invariant 4-Bit `ef4` (`/14`) Non-Normal Period-2 Limit Cycle at `γ = 1`.
    For ANY integer `m : Int`, the strictly contractive non-normal 2×2 matrix
    `A_m = [[-1/2, 3m], [0, -1/2]]` (`ρ = 1/2 < 1`, `B_t ≡ 0`) at `γ = 1` traps
    `s0 = ⟨-12m, 2, 0, -1/2⟩` in the EXACT permanent period-2 limit cycle
    `⟨-12m, 2, 0, -1/2⟩ ↔ ⟨+12m, -2, 0, +1/2⟩` of unbounded amplitude `12 |m|` under **BOTH**
    IEEE-754/Metal `qRoundEven` (`precise::rint`) AND round-half-away-from-zero `qRound`! -/
theorem nonnormal_ef4_period2_invariant_gamma1 (m : Int) :
    let A : Mat2 := ⟨-((1 : Rat) / 2), ((3 * m : Int) : Rat), 0, -((1 : Rat) / 2)⟩
    let s0 : State2 := ⟨-12 * m, 2, 0, -((1 : Rat) / 2)⟩
    let stepEven := stepM2 A 1 qRoundEven qEf4Even
    let stepAway := stepM2 A 1 qRound qEf4Away
    -- Holds identically under IEEE-754 round-to-even (Metal precise::rint):
    (iterStep stepEven 2 s0 = s0 ∧
     (∀ k : Nat, (iterStep stepEven (2 * k) s0).x1 = -12 * m) ∧
     (∀ k : Nat, (iterStep stepEven (2 * k + 1) s0).x1 = 12 * m)) ∧
    -- AND holds identically under round-half-away-from-zero:
    (iterStep stepAway 2 s0 = s0 ∧
     (∀ k : Nat, (iterStep stepAway (2 * k) s0).x1 = -12 * m) ∧
     (∀ k : Nat, (iterStep stepAway (2 * k + 1) s0).x1 = 12 * m)) := by
  dsimp only
  let A : Mat2 := ⟨-((1 : Rat) / 2), ((3 * m : Int) : Rat), 0, -((1 : Rat) / 2)⟩
  let s0 : State2 := ⟨-12 * m, 2, 0, -((1 : Rat) / 2)⟩
  let s1 : State2 := ⟨12 * m, -2, 0, (1 : Rat) / 2⟩
  -- Common algebraic evaluations
  have hu1_0 : -((1 : Rat) / 2) * ((-12 * m : Int) : Rat) + ((3 * m : Int) : Rat) * ((2 : Int) : Rat) + 1 * 0 =
      ((12 * m : Int) : Rat) := by grind
  have hu2_0 : (0 : Rat) * ((-12 * m : Int) : Rat) + (-((1 : Rat) / 2)) * ((2 : Int) : Rat) + 1 * (-((1 : Rat) / 2)) =
      -((3 : Rat) / 2) := by grind
  have hu1_1 : -((1 : Rat) / 2) * ((12 * m : Int) : Rat) + ((3 * m : Int) : Rat) * ((-2 : Int) : Rat) + 1 * 0 =
      ((-12 * m : Int) : Rat) := by grind
  have hu2_1 : (0 : Rat) * ((12 * m : Int) : Rat) + (-((1 : Rat) / 2)) * ((-2 : Int) : Rat) + 1 * ((1 : Rat) / 2) =
      (3 : Rat) / 2 := by grind
  have hr_z0 : ((12 * m : Int) : Rat) - ((12 * m : Int) : Rat) = 0 := by grind
  have hr_z1 : ((-12 * m : Int) : Rat) - ((-12 * m : Int) : Rat) = 0 := by grind
  have hr_p : -((3 : Rat) / 2) - ((-2 : Int) : Rat) = (1 : Rat) / 2 := by grind
  have hr_n : (3 : Rat) / 2 - ((2 : Int) : Rat) = -((1 : Rat) / 2) := by grind
  -- Part 1: qRoundEven (IEEE-754 / Metal precise::rint)
  have he01 : stepM2 A 1 qRoundEven qEf4Even s0 = s1 := by
    unfold stepM2; dsimp only [A, s0, s1]
    rw [hu1_0, hu2_0, qRoundEven_int (12 * m), qRoundEven_neg_three_halves, hr_z0, hr_p]
    have e0 : qEf4Even 0 = 0 := by
      have := qEf4Even_eval 0 0 (by omega) (by omega) (by rw [show (0 : Rat) * 14 = ((0 : Int) : Rat) by grind, qRoundEven_int 0])
      grind
    have ep : qEf4Even ((1 : Rat) / 2) = (1 : Rat) / 2 := by
      have := qEf4Even_eval ((1 : Rat) / 2) 7 (by omega) (by omega) (by rw [show ((1 : Rat) / 2) * 14 = ((7 : Int) : Rat) by grind, qRoundEven_int 7])
      grind
    rw [e0, ep]
  have he10 : stepM2 A 1 qRoundEven qEf4Even s1 = s0 := by
    unfold stepM2; dsimp only [A, s1, s0]
    rw [hu1_1, hu2_1, qRoundEven_int (-12 * m), qRoundEven_three_halves, hr_z1, hr_n]
    have e0 : qEf4Even 0 = 0 := by
      have := qEf4Even_eval 0 0 (by omega) (by omega) (by rw [show (0 : Rat) * 14 = ((0 : Int) : Rat) by grind, qRoundEven_int 0])
      grind
    have en : qEf4Even (-((1 : Rat) / 2)) = -((1 : Rat) / 2) := by
      have := qEf4Even_eval (-((1 : Rat) / 2)) (-7) (by omega) (by omega) (by rw [show (-((1 : Rat) / 2)) * 14 = ((-7 : Int) : Rat) by grind, qRoundEven_int (-7)])
      grind
    rw [e0, en]
  have he_cyc : iterStep (stepM2 A 1 qRoundEven qEf4Even) 2 s0 = s0 := by
    simp only [iterStep, he01, he10]
  have he_2k : ∀ k : Nat, iterStep (stepM2 A 1 qRoundEven qEf4Even) (2 * k) s0 = s0 := by
    intro k; induction k with
    | zero => rfl
    | succ j ih => rw [show 2 * (j + 1) = 2 * j + 2 by omega, iterStep_add, ih, he_cyc]
  -- Part 2: qRound (away-from-zero)
  have ha01 : stepM2 A 1 qRound qEf4Away s0 = s1 := by
    unfold stepM2; dsimp only [A, s0, s1]
    rw [hu1_0, hu2_0, qRound_int (12 * m), qRound_neg_three_halves, hr_z0, hr_p]
    have e0 : qEf4Away 0 = 0 := by
      have := qEf4Away_eval 0 0 (by omega) (by omega) (by rw [show (0 : Rat) * 14 = ((0 : Int) : Rat) by grind, qRound_int 0])
      grind
    have ep : qEf4Away ((1 : Rat) / 2) = (1 : Rat) / 2 := by
      have := qEf4Away_eval ((1 : Rat) / 2) 7 (by omega) (by omega) (by rw [show ((1 : Rat) / 2) * 14 = ((7 : Int) : Rat) by grind, qRound_int 7])
      grind
    rw [e0, ep]
  have ha10 : stepM2 A 1 qRound qEf4Away s1 = s0 := by
    unfold stepM2; dsimp only [A, s1, s0]
    rw [hu1_1, hu2_1, qRound_int (-12 * m), qRound_three_halves, hr_z1, hr_n]
    have e0 : qEf4Away 0 = 0 := by
      have := qEf4Away_eval 0 0 (by omega) (by omega) (by rw [show (0 : Rat) * 14 = ((0 : Int) : Rat) by grind, qRound_int 0])
      grind
    have en : qEf4Away (-((1 : Rat) / 2)) = -((1 : Rat) / 2) := by
      have := qEf4Away_eval (-((1 : Rat) / 2)) (-7) (by omega) (by omega) (by rw [show (-((1 : Rat) / 2)) * 14 = ((-7 : Int) : Rat) by grind, qRound_int (-7)])
      grind
    rw [e0, en]
  have ha_cyc : iterStep (stepM2 A 1 qRound qEf4Away) 2 s0 = s0 := by
    simp only [iterStep, ha01, ha10]
  have ha_2k : ∀ k : Nat, iterStep (stepM2 A 1 qRound qEf4Away) (2 * k) s0 = s0 := by
    intro k; induction k with
    | zero => rfl
    | succ j ih => rw [show 2 * (j + 1) = 2 * j + 2 by omega, iterStep_add, ih, ha_cyc]
  refine ⟨⟨he_cyc, ?_, ?_⟩, ⟨ha_cyc, ?_, ?_⟩⟩
  · intro k; change (iterStep (stepM2 A 1 qRoundEven qEf4Even) (2 * k) s0).x1 = -12 * m; rw [he_2k k]
  · intro k
    change (iterStep (stepM2 A 1 qRoundEven qEf4Even) (2 * k + 1) s0).x1 = 12 * m
    rw [iterStep_add, he_2k k]; simp only [iterStep, he01]; rfl
  · intro k; change (iterStep (stepM2 A 1 qRound qEf4Away) (2 * k) s0).x1 = -12 * m; rw [ha_2k k]
  · intro k
    change (iterStep (stepM2 A 1 qRound qEf4Away) (2 * k + 1) s0).x1 = 12 * m
    rw [iterStep_add, ha_2k k]; simp only [iterStep, ha01]; rfl

private def extA : Mat2 := ⟨-((1 : Rat) / 2), 3, 0, -((1 : Rat) / 2)⟩
private def extStep : State2 → State2 := stepM2 extA (-((1 : Rat) / 2)) qRoundEven qEf4Even

private theorem ext_mkStep (s t : State2) (u1 u2 : Rat) (k1 k2 : Int)
    (hu1 : extA.a11 * (s.x1 : Rat) + extA.a12 * (s.x2 : Rat) + (-((1 : Rat) / 2)) * s.e1 = u1)
    (hu2 : extA.a21 * (s.x1 : Rat) + extA.a22 * (s.x2 : Rat) + (-((1 : Rat) / 2)) * s.e2 = u2)
    (hq1 : qRoundEven u1 = t.x1) (hq2 : qRoundEven u2 = t.x2)
    (h1l : -7 ≤ k1) (h1h : k1 ≤ 7) (hr1 : qRoundEven ((u1 - (t.x1 : Rat)) * 14) = k1) (he1 : (k1 : Rat) / 14 = t.e1)
    (h2l : -7 ≤ k2) (h2h : k2 ≤ 7) (hr2 : qRoundEven ((u2 - (t.x2 : Rat)) * 14) = k2) (he2 : (k2 : Rat) / 14 = t.e2) :
    extStep s = t := by
  dsimp only [extStep, stepM2]
  rw [hu1, hu2, hq1, hq2, qEf4Even_eval _ k1 h1l h1h hr1, qEf4Even_eval _ k2 h2l h2h hr2, he1, he2]

private theorem ext_s0_to_s5 :
    iterStep extStep 5 ⟨-12, 2, 0, -((1 : Rat) / 2)⟩ = ⟨1, 0, (1 : Rat) / 7, 0⟩ := by
  have h01 : extStep ⟨-12, 2, 0, -((1 : Rat) / 2)⟩ = ⟨12, -1, 0, (2 : Rat) / 7⟩ :=
    ext_mkStep _ _ 12 (-((3 : Rat) / 4)) 0 4
      (by dsimp [extA]; grind) (by dsimp [extA]; grind)
      (qRoundEven_int 12) (qRoundEven_unique (by grind) (by grind))
      (by omega) (by omega) (qRoundEven_unique (by grind) (by grind)) (by grind)
      (by omega) (by omega)
      (by rw [show (-((3 : Rat) / 4) - ((-1 : Int) : Rat)) * 14 = ((3 : Int) : Rat) + (1 : Rat) / 2 by grind, qRoundEven_int_add_half 3]; decide) (by grind)
  have h12 : extStep ⟨12, -1, 0, (2 : Rat) / 7⟩ = ⟨-9, 0, 0, (5 : Rat) / 14⟩ :=
    ext_mkStep _ _ (-9) ((5 : Rat) / 14) 0 5
      (by dsimp [extA]; grind) (by dsimp [extA]; grind)
      (qRoundEven_int (-9)) (qRoundEven_unique (by grind) (by grind))
      (by omega) (by omega) (qRoundEven_unique (by grind) (by grind)) (by grind)
      (by omega) (by omega)
      (by rw [show (((5 : Rat) / 14) - ((0 : Int) : Rat)) * 14 = ((5 : Int) : Rat) by grind, qRoundEven_int 5]) (by grind)
  have h23 : extStep ⟨-9, 0, 0, (5 : Rat) / 14⟩ = ⟨4, 0, (1 : Rat) / 2, -((1 : Rat) / 7)⟩ :=
    ext_mkStep _ _ ((9 : Rat) / 2) (-((5 : Rat) / 28)) 7 (-2)
      (by dsimp [extA]; grind) (by dsimp [extA]; grind)
      (by rw [show (9 : Rat) / 2 = ((4 : Int) : Rat) + (1 : Rat) / 2 by grind, qRoundEven_int_add_half 4]; decide)
      (qRoundEven_unique (by grind) (by grind))
      (by omega) (by omega)
      (by rw [show ((9 : Rat) / 2 - ((4 : Int) : Rat)) * 14 = ((7 : Int) : Rat) by grind, qRoundEven_int 7]) (by grind)
      (by omega) (by omega)
      (by rw [show (-((5 : Rat) / 28) - ((0 : Int) : Rat)) * 14 = ((-3 : Int) : Rat) + (1 : Rat) / 2 by grind, qRoundEven_int_add_half (-3)]; decide) (by grind)
  have h34 : extStep ⟨4, 0, (1 : Rat) / 2, -((1 : Rat) / 7)⟩ = ⟨-2, 0, -((2 : Rat) / 7), (1 : Rat) / 14⟩ :=
    ext_mkStep _ _ (-((9 : Rat) / 4)) ((1 : Rat) / 14) (-4) 1
      (by dsimp [extA]; grind) (by dsimp [extA]; grind)
      (qRoundEven_unique (by grind) (by grind)) (qRoundEven_unique (by grind) (by grind))
      (by omega) (by omega)
      (by rw [show (-((9 : Rat) / 4) - ((-2 : Int) : Rat)) * 14 = ((-4 : Int) : Rat) + (1 : Rat) / 2 by grind, qRoundEven_int_add_half (-4)]; decide) (by grind)
      (by omega) (by omega)
      (by rw [show ((1 : Rat) / 14 - ((0 : Int) : Rat)) * 14 = ((1 : Int) : Rat) by grind, qRoundEven_int 1]) (by grind)
  have h45 : extStep ⟨-2, 0, -((2 : Rat) / 7), (1 : Rat) / 14⟩ = ⟨1, 0, (1 : Rat) / 7, 0⟩ :=
    ext_mkStep _ _ ((8 : Rat) / 7) (-((1 : Rat) / 28)) 2 0
      (by dsimp [extA]; grind) (by dsimp [extA]; grind)
      (qRoundEven_unique (by grind) (by grind)) (qRoundEven_unique (by grind) (by grind))
      (by omega) (by omega)
      (by rw [show ((8 : Rat) / 7 - ((1 : Int) : Rat)) * 14 = ((2 : Int) : Rat) by grind, qRoundEven_int 2]) (by grind)
      (by omega) (by omega)
      (by rw [show (-((1 : Rat) / 28) - ((0 : Int) : Rat)) * 14 = -((1 : Rat) / 2) by grind, qRoundEven_neg_half]) (by grind)
  simp only [iterStep, h01, h12, h23, h34, h45]

private theorem ext_s5_to_z :
    iterStep extStep 5 ⟨1, 0, (1 : Rat) / 7, 0⟩ = ⟨0, 0, 0, 0⟩ := by
  have h56 : extStep ⟨1, 0, (1 : Rat) / 7, 0⟩ = ⟨-1, 0, (3 : Rat) / 7, 0⟩ :=
    ext_mkStep _ _ (-((4 : Rat) / 7)) 0 6 0
      (by dsimp [extA]; grind) (by dsimp [extA]; grind)
      (qRoundEven_unique (by grind) (by grind)) (qRoundEven_int 0)
      (by omega) (by omega)
      (by rw [show (-((4 : Rat) / 7) - ((-1 : Int) : Rat)) * 14 = ((6 : Int) : Rat) by grind, qRoundEven_int 6]) (by grind)
      (by omega) (by omega) (qRoundEven_unique (by grind) (by grind)) (by grind)
  have h67 : extStep ⟨-1, 0, (3 : Rat) / 7, 0⟩ = ⟨0, 0, (2 : Rat) / 7, 0⟩ :=
    ext_mkStep _ _ ((2 : Rat) / 7) 0 4 0
      (by dsimp [extA]; grind) (by dsimp [extA]; grind)
      (qRoundEven_unique (by grind) (by grind)) (qRoundEven_int 0)
      (by omega) (by omega)
      (by rw [show ((2 : Rat) / 7 - ((0 : Int) : Rat)) * 14 = ((4 : Int) : Rat) by grind, qRoundEven_int 4]) (by grind)
      (by omega) (by omega) (qRoundEven_unique (by grind) (by grind)) (by grind)
  have h78 : extStep ⟨0, 0, (2 : Rat) / 7, 0⟩ = ⟨0, 0, -((1 : Rat) / 7), 0⟩ :=
    ext_mkStep _ _ (-((1 : Rat) / 7)) 0 (-2) 0
      (by dsimp [extA]; grind) (by dsimp [extA]; grind)
      (qRoundEven_unique (by grind) (by grind)) (qRoundEven_int 0)
      (by omega) (by omega)
      (by rw [show (-((1 : Rat) / 7) - ((0 : Int) : Rat)) * 14 = ((-2 : Int) : Rat) by grind, qRoundEven_int (-2)]) (by grind)
      (by omega) (by omega) (qRoundEven_unique (by grind) (by grind)) (by grind)
  have h89 : extStep ⟨0, 0, -((1 : Rat) / 7), 0⟩ = ⟨0, 0, (1 : Rat) / 14, 0⟩ :=
    ext_mkStep _ _ ((1 : Rat) / 14) 0 1 0
      (by dsimp [extA]; grind) (by dsimp [extA]; grind)
      (qRoundEven_unique (by grind) (by grind)) (qRoundEven_int 0)
      (by omega) (by omega)
      (by rw [show ((1 : Rat) / 14 - ((0 : Int) : Rat)) * 14 = ((1 : Int) : Rat) by grind, qRoundEven_int 1]) (by grind)
      (by omega) (by omega) (qRoundEven_unique (by grind) (by grind)) (by grind)
  have h9z : extStep ⟨0, 0, (1 : Rat) / 14, 0⟩ = ⟨0, 0, 0, 0⟩ :=
    ext_mkStep _ _ (-((1 : Rat) / 28)) 0 0 0
      (by dsimp [extA]; grind) (by dsimp [extA]; grind)
      (qRoundEven_unique (by grind) (by grind)) (qRoundEven_int 0)
      (by omega) (by omega)
      (by rw [show (-((1 : Rat) / 28) - ((0 : Int) : Rat)) * 14 = -((1 : Rat) / 2) by grind, qRoundEven_neg_half]) (by grind)
      (by omega) (by omega) (qRoundEven_unique (by grind) (by grind)) (by grind)
  simp only [iterStep, h56, h67, h78, h89, h9z]

/-- Theorem 2.4(b) — Single-Point (`m = 1`) Witness for Full Extinction at Optimal `γ⋆ = g = -1/2` (`qRoundEven`).
    Starting from the `m = 1` initial state `s0 = ⟨-12, 2, 0, -1/2⟩` of Theorem 2.4(a),
    `stepM2 A (-1/2) qRoundEven qEf4Even` reaches exact `⟨0, 0, 0, 0⟩` in 10 steps
    and remains exact zero for all `t ≥ 10`. -/
theorem nonnormal_ef4_even_full_extinction :
    let A : Mat2 := ⟨-((1 : Rat) / 2), 3, 0, -((1 : Rat) / 2)⟩
    let s0 : State2 := ⟨-12, 2, 0, -((1 : Rat) / 2)⟩
    let step := stepM2 A (-((1 : Rat) / 2)) qRoundEven qEf4Even
    let z : State2 := ⟨0, 0, 0, 0⟩
    iterStep step 10 s0 = z ∧ ∀ k : Nat, iterStep step (10 + k) s0 = z := by
  dsimp only
  have hzz : extStep ⟨0, 0, 0, 0⟩ = ⟨0, 0, 0, 0⟩ :=
    ext_mkStep _ _ 0 0 0 0
      (by dsimp [extA]; grind) (by dsimp [extA]; grind)
      (qRoundEven_int 0) (qRoundEven_int 0)
      (by omega) (by omega) (qRoundEven_unique (by grind) (by grind)) (by grind)
      (by omega) (by omega) (qRoundEven_unique (by grind) (by grind)) (by grind)
  have h10 : iterStep extStep 10 ⟨-12, 2, 0, -((1 : Rat) / 2)⟩ = ⟨0, 0, 0, 0⟩ := by
    rw [show (10 : Nat) = 5 + 5 by decide, iterStep_add, ext_s0_to_s5, ext_s5_to_z]
  refine ⟨h10, ?_⟩
  intro k
  change iterStep extStep (10 + k) ⟨-12, 2, 0, -((1 : Rat) / 2)⟩ = ⟨0, 0, 0, 0⟩
  rw [iterStep_add, h10]
  induction k with
  | zero => rfl
  | succ j ih => simp only [iterStep, hzz]; exact ih

/-- Theorem 2.4(c) — Honest High-`g` (`g = 19/20 > 15/16`) Boundary:
    Even optimal Model I centered `1.00/15` (`qRoundEven`, `qEf4C15`) STILL admits an exact
    non-normal deadband fixed point of unbounded amplitude `32 |k|` when `g = 19/20 > 15/16`
    (`A_k = [[19/20, 3k], [0, 19/20]]`, `B_t ≡ 0`) because `19/20 * (1 - 7/15) = 38/75 > 1/2`! -/
theorem nonnormal_model1_c15_high_g_deadband_fixed_point (k : Int) :
    let A : Mat2 := ⟨(19 : Rat) / 20, ((3 * k : Int) : Rat), 0, (19 : Rat) / 20⟩
    let s0 : State2 := ⟨32 * k, 1, 0, -((7 : Rat) / 15)⟩
    let step := stepM1 A 1 qRoundEven qEf4C15
    step s0 = s0 ∧ ∀ n : Nat, (iterStep step n s0).x1 = 32 * k := by
  dsimp only
  let A : Mat2 := ⟨(19 : Rat) / 20, ((3 * k : Int) : Rat), 0, (19 : Rat) / 20⟩
  let s0 : State2 := ⟨32 * k, 1, 0, -((7 : Rat) / 15)⟩
  have hfix : stepM1 A 1 qRoundEven qEf4C15 s0 = s0 := by
    unfold stepM1; dsimp only [A, s0]
    have hu1 : (19 : Rat) / 20 * (((32 * k : Int) : Rat) + 1 * 0) +
        ((3 * k : Int) : Rat) * (((1 : Int) : Rat) + 1 * (-((7 : Rat) / 15))) =
        ((32 * k : Int) : Rat) := by grind
    have hu2 : (0 : Rat) * (((32 * k : Int) : Rat) + 1 * 0) +
        (19 : Rat) / 20 * (((1 : Int) : Rat) + 1 * (-((7 : Rat) / 15))) =
        (38 : Rat) / 75 := by grind
    rw [hu1, hu2, qRoundEven_int (32 * k), qRoundEven_unique (k := 1) (by grind) (by grind)]
    have hr1 : ((32 * k : Int) : Rat) - ((32 * k : Int) : Rat) = 0 := by grind
    have hr2 : (38 : Rat) / 75 - ((1 : Int) : Rat) = -((37 : Rat) / 75) := by grind
    rw [hr1, hr2, qEf4C15_zero]
    have he2 : qEf4C15 (-((37 : Rat) / 75)) = -((7 : Rat) / 15) := by
      unfold qEf4C15
      have hr : qRoundEven (-((37 : Rat) / 75) * 15) = -7 :=
        qRoundEven_unique (k := -7) (by grind) (by grind)
      rw [hr]; unfold clampInt; grind
    rw [he2]
  refine ⟨hfix, ?_⟩
  intro n
  change (iterStep (stepM1 A 1 qRoundEven qEf4C15) n s0).x1 = 32 * k
  have hiter : ∀ t, iterStep (stepM1 A 1 qRoundEven qEf4C15) t s0 = s0 := by
    intro t; induction t with
    | zero => rfl
    | succ j ih => simp only [iterStep, hfix]; exact ih
  rw [hiter n]
