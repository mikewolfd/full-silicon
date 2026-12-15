import Init.Data.Rat

/-!
# Package 1 (`fs-ihlv`): Machine-Checked Pure-Kernel Lean 4.36 Proofs
# EC-E8 8D Lattice Shell+Index & Pair-tANS Rate-Distortion / Converse Theorems

Self-contained pure-kernel Lean 4.36 (`Init.Data.Rat` only, zero Mathlib,
zero `sorry`, zero `native_decide`, zero custom axioms).
Matches `ECE8Spec.lean` declaration-for-declaration up to `:=`.

## Explicit Modeling Scope
- `e8ShellCount k` encodes Jacobi `Θ_{E₈}(q) = E₄(q)` (`1` at `0`, `240·σ₃(k)` for `k ≥ 1`) by
  definition; direct lattice DP parity for `k = 0..6` is cross-checked in `verify_ec_e8_exact_q.py`.
- In `plugin_ceiling_violates_shannon_rd_327680`, `(381/500)·log₂(10) > 2.53` is the **i.i.d. Gaussian**
  Shannon RD floor `R_N(15.24 dB)` (violation holds whenever `D_KL(p_X || N) + I_corr < 143/600 ≈ 0.238 bpw`).
- `finProdCodeLen` models idealized / Benford-stationary quantized-frequency ANS cross-entropy
  `∑ (c_i/M) log₂(L/F_i)` (exact for rANS and asymptotic tANS; omits `< 0.002 bpw` `O(1/L)` finite-state
  spread residual at `L = 512`). Per-weight Pair-tANS bounds divide per-pair bounds by `2` weights/pair.
-/

/-- Exact rational natural-number power. -/
def rpow (x : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => x * rpow x n

/-- Sum of a `Fin K`-indexed natural-number count vector. -/
def finSum : {K : Nat} → (Fin K → Nat) → Nat
  | 0, _ => 0
  | _ + 1, f => f 0 + finSum (fun i => f i.succ)

/-- Number of active (`c i > 0`) symbols in an empirical count vector. -/
def finActiveCount : {K : Nat} → (Fin K → Nat) → Nat
  | 0, _ => 0
  | _ + 1, f => (if 0 < f 0 then 1 else 0) + finActiveCount (fun i => f i.succ)

/-- Exact log-free exponentiated empirical plug-in entropy `2^(M * H_plug-in) = ∏_{c_i > 0} (M / c_i)^(c_i)`. -/
def finProdInvFreq (M : Nat) : {K : Nat} → (Fin K → Nat) → Rat
  | 0, _ => 1
  | _ + 1, f =>
    (if 0 < f 0 then rpow ((M : Rat) / (f 0 : Rat)) (f 0) else 1) *
    finProdInvFreq M (fun i => f i.succ)

/-- Sum of `f i` restricted to indices satisfying predicate `p`. -/
def finSumWhere {K : Nat} (p : Fin K → Bool) (f : Fin K → Nat) : Nat :=
  finSum (fun i => if p i then f i else 0)

/-- Cardinality of indices in `Fin K` satisfying predicate `p`. -/
def finCountWhere {K : Nat} (p : Fin K → Bool) : Nat :=
  finSum (fun i => if p i then 1 else 0)

/-- Exact log-free exponentiated idealized quantized-frequency ANS code length `∏_{p i, c_i > 0} (L / F_i)^(c_i)` over subset `p`. -/
def finProdCodeLen (L : Nat) : {K : Nat} → (Fin K → Bool) → (Fin K → Nat) → (Fin K → Nat) → Rat
  | 0, _, _, _ => 1
  | _ + 1, p, c, F =>
    (if p 0 && 0 < c 0 then rpow ((L : Rat) / (F 0 : Rat)) (c 0) else 1) *
    finProdCodeLen L (fun i => p i.succ) (fun i => c i.succ) (fun i => F i.succ)

/-- Helper accumulating cubes of divisors of `k` in `1..d`. -/
def sigma3Aux (k : Nat) : Nat → Nat
  | 0 => 0
  | d + 1 => (if k % (d + 1) = 0 then (d + 1) ^ 3 else 0) + sigma3Aux k d

/-- Divisor cube sum `σ₃(k) = ∑_{d | k} d³`. -/
def sigma3 (k : Nat) : Nat :=
  sigma3Aux k k

/-- Classical Jacobi theta-series shell cardinality `N_{E₈}(2k)` of the `E₈` lattice
    (`1` at `k = 0`, `240 * σ₃(k)` for `k ≥ 1`, via `Θ_{E₈} = E₄`). -/
def e8ShellCount (k : Nat) : Nat :=
  if k = 0 then 1 else 240 * sigma3 k

/-- Per-weight FP16 group-scale overhead `16 / g` bpw for group size `g`. -/
def fp16ScaleOverhead (g : Nat) : Rat :=
  (16 : Rat) / (g : Rat)

/-- Net coded bitrate decomposition `rawRate + scaleOverhead + hdrOverhead` (bpw). -/
def ecE8NetRate (rawRate scaleOverhead hdrOverhead : Rat) : Rat :=
  rawRate + scaleOverhead + hdrOverhead

/-! ## Private Algebraic Helpers: `Rat`, `rpow`, and Pure-Kernel Weighted AM-GM -/

private theorem sq_nonneg (x : Rat) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Rat.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := by grind
    have h := Rat.mul_nonneg hnx hnx
    grind

private theorem rat_pos_of_nat_pos {n : Nat} (hn : 0 < n) : (0 : Rat) < (n : Rat) := by
  have h1 : ((1 : Nat) : Rat) ≤ (n : Rat) := by
    exact Rat.natCast_le_natCast.mpr hn
  grind

private theorem rat_nonneg_of_nat (n : Nat) : (0 : Rat) ≤ (n : Rat) := by
  have h0 : ((0 : Nat) : Rat) ≤ (n : Rat) := Rat.natCast_le_natCast.mpr (Nat.zero_le n)
  grind

private theorem rat_ne_zero_of_pos {x : Rat} (hx : 0 < x) : x ≠ 0 := by
  intro h; rw [h] at hx; exact (by decide : ¬ ((0 : Rat) < 0)) hx

private theorem rat_div_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a / b := by
  by_cases h0 : b = 0
  · subst h0; rw [Rat.div_def, Rat.inv_zero, Rat.mul_zero]; exact (by decide : (0 : Rat) ≤ 0)
  · have hbpos : 0 < b := by grind
    have hinv : 0 ≤ b⁻¹ := by
      by_cases hi : 0 ≤ b⁻¹
      · exact hi
      · exfalso
        have hni : 0 ≤ -b⁻¹ := by grind
        have hprod := Rat.mul_nonneg hb hni
        have hc : b * b⁻¹ = 1 := Rat.mul_inv_cancel b h0
        grind
    rw [Rat.div_def]
    exact Rat.mul_nonneg ha hinv

private theorem rat_inv_pos {b : Rat} (hb : 0 < b) : 0 < b⁻¹ := by
  have hne : b ≠ 0 := rat_ne_zero_of_pos hb
  have hc : b * b⁻¹ = 1 := Rat.mul_inv_cancel b hne
  by_cases hi : 0 < b⁻¹
  · exact hi
  · exfalso
    have hni : 0 ≤ -b⁻¹ := by grind
    have hprod := Rat.mul_nonneg (by grind : 0 ≤ b) hni
    grind

private theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact Rat.mul_pos ha (rat_inv_pos hb)

private theorem rat_div_mul_cancel {a b : Rat} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel b hb, Rat.mul_one]

private theorem rat_mul_div_cancel {a b : Rat} (hb : b ≠ 0) : (a * b) / b = a := by
  rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel b hb, Rat.mul_one]

private theorem rat_div_le_div_of_le_left {a b c : Rat} (ha : 0 ≤ a) (hb : 0 < b) (hbc : b ≤ c) :
    a / c ≤ a / b := by
  have hc : 0 < c := by grind
  have hbne : b ≠ 0 := rat_ne_zero_of_pos hb
  have hcne : c ≠ 0 := rat_ne_zero_of_pos hc
  have hbc_pos : 0 < b * c := Rat.mul_pos hb hc
  have hbc_ne : b * c ≠ 0 := rat_ne_zero_of_pos hbc_pos
  have h1 : a * b ≤ a * c := Rat.mul_le_mul_of_nonneg_left hbc ha
  have hinv : 0 < (b * c)⁻¹ := rat_inv_pos hbc_pos
  have h2 := Rat.mul_le_mul_of_nonneg_right h1 (by grind : 0 ≤ (b * c)⁻¹)
  have hL : (a * b) * (b * c)⁻¹ = a / c := by
    have hmul : ((a * b) * (b * c)⁻¹) * (b * c) = (a / c) * (b * c) := by
      rw [Rat.mul_assoc, Rat.inv_mul_cancel _ hbc_ne, Rat.mul_one]
      have : (a / c) * (b * c) = ((a / c) * c) * b := by grind
      rw [this, rat_div_mul_cancel hcne]
    have h4 := congrArg (fun z => z * (b * c)⁻¹) hmul
    simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hbc_ne, Rat.mul_one] at h4
    grind
  have hR : (a * c) * (b * c)⁻¹ = a / b := by
    have hmul : ((a * c) * (b * c)⁻¹) * (b * c) = (a / b) * (b * c) := by
      rw [Rat.mul_assoc, Rat.inv_mul_cancel _ hbc_ne, Rat.mul_one]
      have : (a / b) * (b * c) = ((a / b) * b) * c := by grind
      rw [this, rat_div_mul_cancel hbne]
    have h4 := congrArg (fun z => z * (b * c)⁻¹) hmul
    simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hbc_ne, Rat.mul_one] at h4
    grind
  rw [hL, hR] at h2
  exact h2

private theorem rat_le_of_mul_le_mul_left {a b c : Rat} (hc : 0 < c) (h : c * a ≤ c * b) : a ≤ b := by
  have hinv : 0 ≤ c⁻¹ := by grind [rat_inv_pos hc]
  have h1 := Rat.mul_le_mul_of_nonneg_left h hinv
  have hne : c ≠ 0 := rat_ne_zero_of_pos hc
  simp only [← Rat.mul_assoc, Rat.inv_mul_cancel c hne, Rat.one_mul] at h1
  exact h1

private theorem rat_le_of_mul_le_mul_right {a b c : Rat} (hc : 0 < c) (h : a * c ≤ b * c) : a ≤ b := by
  apply rat_le_of_mul_le_mul_left hc
  grind

private theorem rpow_zero (x : Rat) : rpow x 0 = 1 := rfl
private theorem rpow_succ (x : Rat) (n : Nat) : rpow x (n + 1) = x * rpow x n := rfl

private theorem rpow_nonneg {x : Rat} (hx : 0 ≤ x) (n : Nat) : 0 ≤ rpow x n := by
  induction n with
  | zero => simp only [rpow_zero]; grind
  | succ k ih => simp only [rpow_succ]; exact Rat.mul_nonneg hx ih

private theorem rpow_pos {x : Rat} (hx : 0 < x) (n : Nat) : 0 < rpow x n := by
  induction n with
  | zero => simp only [rpow_zero]; grind
  | succ k ih => simp only [rpow_succ]; exact Rat.mul_pos hx ih

private theorem rpow_ne_zero {b : Rat} (hb : b ≠ 0) (n : Nat) : rpow b n ≠ 0 := by
  induction n with
  | zero => simp only [rpow_zero]; grind
  | succ k ih =>
    intro h0
    simp only [rpow_succ] at h0
    have hmul := congrArg (fun z => b⁻¹ * z) h0
    rw [← Rat.mul_assoc, Rat.inv_mul_cancel b hb, Rat.one_mul, Rat.mul_zero] at hmul
    exact ih hmul

private theorem rpow_add (x : Rat) (a b : Nat) : rpow x (a + b) = rpow x a * rpow x b := by
  induction a with
  | zero => simp only [Nat.zero_add, rpow_zero, Rat.one_mul]
  | succ k ih =>
    rw [Nat.succ_add, rpow_succ, rpow_succ, ih, Rat.mul_assoc]

private theorem rpow_mul_base (x y : Rat) (n : Nat) : rpow (x * y) n = rpow x n * rpow y n := by
  induction n with
  | zero => simp only [rpow_zero]; grind
  | succ k ih =>
    simp only [rpow_succ, ih]
    grind

private theorem rpow_div (a b : Rat) (hb : b ≠ 0) (n : Nat) :
    rpow (a / b) n = rpow a n / rpow b n := by
  induction n with
  | zero => simp only [rpow_zero]; grind
  | succ k ih =>
    simp only [rpow_succ, ih]
    have hbk : rpow b k ≠ 0 := rpow_ne_zero hb k
    have hne : b * rpow b k ≠ 0 := by
      intro h0
      have h1 := congrArg (fun z => b⁻¹ * z) h0
      rw [← Rat.mul_assoc, Rat.inv_mul_cancel b hb, Rat.one_mul, Rat.mul_zero] at h1
      exact hbk h1
    have hprod : (a / b * (rpow a k / rpow b k)) * (b * rpow b k) =
        (a * rpow a k / (b * rpow b k)) * (b * rpow b k) := by
      rw [rat_div_mul_cancel hne]
      have hL : a / b * (rpow a k / rpow b k) * (b * rpow b k) =
          ((a / b) * b) * ((rpow a k / rpow b k) * rpow b k) := by grind
      rw [hL, rat_div_mul_cancel hb, rat_div_mul_cancel hbk]
    have h4 := congrArg (fun z => z * (b * rpow b k)⁻¹) hprod
    simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hne, Rat.mul_one] at h4
    grind

private theorem rpow_mul_exp (x : Rat) (a b : Nat) : rpow (rpow x a) b = rpow x (a * b) := by
  induction b with
  | zero => simp only [Nat.mul_zero, rpow_zero]
  | succ k ih =>
    rw [rpow_succ, ih, Nat.mul_succ, Nat.add_comm, rpow_add]

private theorem rpow_le_rpow {x y : Rat} (hx : 0 ≤ x) (hxy : x ≤ y) (n : Nat) :
    rpow x n ≤ rpow y n := by
  induction n with
  | zero => simp only [rpow_zero]; grind
  | succ k ih =>
    simp only [rpow_succ]
    have hy : 0 ≤ y := by grind
    have h1 : x * rpow x k ≤ x * rpow y k := Rat.mul_le_mul_of_nonneg_left ih hx
    have h2 : x * rpow y k ≤ y * rpow y k := Rat.mul_le_mul_of_nonneg_right hxy (rpow_nonneg hy k)
    grind

private theorem rpow_lt_rpow {x y : Rat} (hx : 0 ≤ x) (hxy : x < y) {n : Nat} (hn : 0 < n) :
    rpow x n < rpow y n := by
  cases n with
  | zero => omega
  | succ k =>
    induction k with
    | zero => simp only [rpow_succ, rpow_zero]; grind
    | succ m ih =>
      rw [rpow_succ x (m + 1), rpow_succ y (m + 1)]
      have hy : 0 < y := by grind
      have hih : rpow x (m + 1) < rpow y (m + 1) := ih (Nat.succ_pos m)
      have h1 : x * rpow x (m + 1) ≤ y * rpow x (m + 1) :=
        Rat.mul_le_mul_of_nonneg_right (by grind) (rpow_nonneg hx (m + 1))
      have h2 : y * rpow x (m + 1) < y * rpow y (m + 1) := by
        have hd : 0 < rpow y (m + 1) - rpow x (m + 1) := by grind
        have hp : 0 < y * (rpow y (m + 1) - rpow x (m + 1)) := Rat.mul_pos hy hd
        grind
      grind

private theorem rpow_natCast (a n : Nat) : rpow (a : Rat) n = ((a ^ n : Nat) : Rat) := by
  induction n with
  | zero => simp only [rpow_zero, Nat.pow_zero]; grind
  | succ k ih =>
    rw [rpow_succ, ih, Nat.pow_succ, Nat.mul_comm]
    grind

/-- Elementary Bernoulli product inequality: for all `n : Nat` and `t : Rat` with `0 ≤ 1 + t`,
    `(1 + t)^n * (1 - n * t) ≤ 1`. -/
private theorem bernoulli_prod_le_one (n : Nat) (t : Rat) (ht : 0 ≤ 1 + t) :
    rpow (1 + t) n * (1 - (n : Rat) * t) ≤ 1 := by
  induction n with
  | zero => unfold rpow; grind
  | succ k ih =>
    unfold rpow
    have hsq : 0 ≤ t * t := sq_nonneg t
    have hk1 : (0 : Rat) ≤ ((k + 1 : Nat) : Rat) := rat_nonneg_of_nat (k + 1)
    have hnonneg : 0 ≤ ((k + 1 : Nat) : Rat) * (t * t) := Rat.mul_nonneg hk1 hsq
    have hstep : (1 + t) * (1 - ((k + 1 : Nat) : Rat) * t) ≤ 1 - (k : Rat) * t := by
      have hid : (1 + t) * (1 - ((k + 1 : Nat) : Rat) * t) =
          (1 - (k : Rat) * t) - ((k + 1 : Nat) : Rat) * (t * t) := by grind
      grind
    have hmul := Rat.mul_le_mul_of_nonneg_left hstep (rpow_nonneg ht k)
    have hassoc : (1 + t) * rpow (1 + t) k * (1 - ((k + 1 : Nat) : Rat) * t) =
        rpow (1 + t) k * ((1 + t) * (1 - ((k + 1 : Nat) : Rat) * t)) := by grind
    rw [hassoc]
    grind

/-- Single-element induction step for pure-kernel rational AM-GM. -/
private theorem am_gm_add_one {n : Nat} {P S a : Rat}
    (hS : 0 ≤ S) (ha : 0 ≤ a)
    (hIH : rpow (n : Rat) n * P ≤ rpow S n) :
    rpow ((n + 1 : Nat) : Rat) (n + 1) * (P * a) ≤ rpow (S + a) (n + 1) := by
  cases n with
  | zero =>
    simp only [rpow_zero, rpow_succ] at hIH ⊢
    have hP1 : P ≤ 1 := by grind
    have hPa : P * a ≤ 1 * a := Rat.mul_le_mul_of_nonneg_right hP1 ha
    grind
  | succ m =>
    let k := m + 1
    have hk_pos : (0 : Rat) < (k : Rat) := rat_pos_of_nat_pos (Nat.succ_pos m)
    have hk1_pos : (0 : Rat) < ((k + 1 : Nat) : Rat) := rat_pos_of_nat_pos (Nat.succ_pos k)
    by_cases hSa : S + a = 0
    · have ha0 : a = 0 := by grind
      rw [ha0, Rat.mul_zero, Rat.mul_zero]
      exact rpow_nonneg (by grind) (k + 1)
    · have hSa_pos : 0 < S + a := by grind
      let A := (S + a) / ((k + 1 : Nat) : Rat)
      have hA_pos : 0 < A := rat_div_pos hSa_pos hk1_pos
      have hkA_pos : 0 < (k : Rat) * A := Rat.mul_pos hk_pos hA_pos
      have hA_ne : A ≠ 0 := rat_ne_zero_of_pos hA_pos
      have hkA_ne : (k : Rat) * A ≠ 0 := rat_ne_zero_of_pos hkA_pos
      have hk1_ne : ((k + 1 : Nat) : Rat) ≠ 0 := rat_ne_zero_of_pos hk1_pos
      have hA_sum : ((k + 1 : Nat) : Rat) * A = S + a := by
        have := rat_div_mul_cancel (a := S + a) hk1_ne
        grind
      let t := (A - a) / ((k : Rat) * A)
      have h1pt : 1 + t = S / ((k : Rat) * A) := by
        have hmul : (1 + t) * ((k : Rat) * A) = (S / ((k : Rat) * A)) * ((k : Rat) * A) := by
          rw [rat_div_mul_cancel hkA_ne]
          have ht : t * ((k : Rat) * A) = A - a := rat_div_mul_cancel hkA_ne
          grind
        have h4 := congrArg (fun z => z * ((k : Rat) * A)⁻¹) hmul
        simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hkA_ne, Rat.mul_one] at h4
        grind
      have h1mt : 1 - (k : Rat) * t = a / A := by
        have hmul : (1 - (k : Rat) * t) * A = (a / A) * A := by
          rw [rat_div_mul_cancel hA_ne]
          have ht : t * ((k : Rat) * A) = A - a := rat_div_mul_cancel hkA_ne
          grind
        have h4 := congrArg (fun z => z * A⁻¹) hmul
        simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hA_ne, Rat.mul_one] at h4
        grind
      have h1pt_nn : 0 ≤ 1 + t := by
        rw [h1pt]; exact rat_div_nonneg hS (by grind)
      have hbern := bernoulli_prod_le_one k t h1pt_nn
      rw [h1pt, h1mt] at hbern
      have hpow_div : rpow (S / ((k : Rat) * A)) k = rpow S k / rpow ((k : Rat) * A) k :=
        rpow_div S ((k : Rat) * A) hkA_ne k
      rw [hpow_div] at hbern
      have hden_pos : 0 < rpow ((k : Rat) * A) k * A :=
        Rat.mul_pos (rpow_pos hkA_pos k) hA_pos
      have hden_ne : rpow ((k : Rat) * A) k ≠ 0 := rat_ne_zero_of_pos (rpow_pos hkA_pos k)
      have hmul_b := Rat.mul_le_mul_of_nonneg_right hbern (by grind : 0 ≤ rpow ((k : Rat) * A) k * A)
      have hLHS : (rpow S k / rpow ((k : Rat) * A) k) * (a / A) * (rpow ((k : Rat) * A) k * A) =
          rpow S k * a := by
        have : (rpow S k / rpow ((k : Rat) * A) k) * (a / A) * (rpow ((k : Rat) * A) k * A) =
            ((rpow S k / rpow ((k : Rat) * A) k) * rpow ((k : Rat) * A) k) * ((a / A) * A) := by
          grind
        rw [this, rat_div_mul_cancel hden_ne, rat_div_mul_cancel hA_ne]
      have hRHS : 1 * (rpow ((k : Rat) * A) k * A) = rpow (k : Rat) k * rpow A (k + 1) := by
        rw [rpow_mul_base, show rpow A (k + 1) = A * rpow A k from rpow_succ A k]
        grind
      rw [hLHS, hRHS] at hmul_b
      have hIH_a : rpow (k : Rat) k * (P * a) ≤ rpow S k * a := by
        have := Rat.mul_le_mul_of_nonneg_right hIH ha
        grind
      have hchain : rpow (k : Rat) k * (P * a) ≤ rpow (k : Rat) k * rpow A (k + 1) := by grind
      have hPA : P * a ≤ rpow A (k + 1) :=
        rat_le_of_mul_le_mul_left (rpow_pos hk_pos k) hchain
      have hscale := Rat.mul_le_mul_of_nonneg_left hPA
        (rpow_nonneg (rat_nonneg_of_nat (k + 1)) (k + 1))
      have hfin : rpow ((k + 1 : Nat) : Rat) (k + 1) * rpow A (k + 1) = rpow (S + a) (k + 1) := by
        rw [← rpow_mul_base, hA_sum]
      rw [hfin] at hscale
      exact hscale

/-- Adding `m` equal copies of `a` to the AM-GM invariant. -/
private theorem am_gm_add_rep (m : Nat) :
    ∀ {n : Nat} {P S a : Rat},
      0 ≤ P → 0 ≤ S → 0 ≤ a →
      rpow (n : Rat) n * P ≤ rpow S n →
      rpow ((n + m : Nat) : Rat) (n + m) * (P * rpow a m) ≤ rpow (S + (m : Rat) * a) (n + m) := by
  induction m with
  | zero =>
    intro n P S a _ _ _ hIH
    have h0 : S + ((0 : Nat) : Rat) * a = S := by grind
    rw [Nat.add_zero, rpow_zero, Rat.mul_one, h0]
    exact hIH
  | succ j ih =>
    intro n P S a hP hS ha hIH
    have hstep := ih hP hS ha hIH
    have hP' : 0 ≤ P * rpow a j := Rat.mul_nonneg hP (rpow_nonneg ha j)
    have hS' : 0 ≤ S + (j : Rat) * a := by
      have := Rat.mul_nonneg (rat_nonneg_of_nat j) ha
      grind
    have hnext := am_gm_add_one hS' ha hstep
    have hrhs : S + (j : Rat) * a + a = S + ((j + 1 : Nat) : Rat) * a := by grind
    have hlhs : P * rpow a j * a = P * rpow a (j + 1) := by rw [rpow_succ]; grind
    have hadd : n + j + 1 = n + (j + 1) := Nat.add_assoc n j 1
    rw [hrhs, hlhs, hadd] at hnext
    exact hnext

/-- Weighted rational product `∏_i x_i^(w_i)`. -/
private def finProdPow : {K : Nat} → (Fin K → Nat) → (Fin K → Rat) → Rat
  | 0, _, _ => 1
  | _ + 1, w, x => rpow (x 0) (w 0) * finProdPow (fun i => w i.succ) (fun i => x i.succ)

/-- Weighted rational sum `∑_i w_i * x_i`. -/
private def finWeightedSum : {K : Nat} → (Fin K → Nat) → (Fin K → Rat) → Rat
  | 0, _, _ => 0
  | _ + 1, w, x => (w 0 : Rat) * x 0 + finWeightedSum (fun i => w i.succ) (fun i => x i.succ)

private theorem finProdPow_nonneg :
    ∀ {K : Nat} (w : Fin K → Nat) (x : Fin K → Rat),
      (∀ i, 0 ≤ x i) → 0 ≤ finProdPow w x
  | 0, _, _, _ => by unfold finProdPow; decide
  | _ + 1, w, x, hx => by
    unfold finProdPow
    exact Rat.mul_nonneg (rpow_nonneg (hx 0) (w 0))
      (finProdPow_nonneg (fun i => w i.succ) (fun i => x i.succ) (fun i => hx i.succ))

private theorem finWeightedSum_nonneg :
    ∀ {K : Nat} (w : Fin K → Nat) (x : Fin K → Rat),
      (∀ i, 0 ≤ x i) → 0 ≤ finWeightedSum w x
  | 0, _, _, _ => by unfold finWeightedSum; decide
  | _ + 1, w, x, hx => by
    unfold finWeightedSum
    have h0 := Rat.mul_nonneg (rat_nonneg_of_nat (w 0)) (hx 0)
    have h1 := finWeightedSum_nonneg (fun i => w i.succ) (fun i => x i.succ) (fun i => hx i.succ)
    grind

/-- Full pure-kernel weighted rational AM-GM:
    `(∑ w_i)^(∑ w_i) * ∏ x_i^(w_i) ≤ (∑ w_i x_i)^(∑ w_i)`. -/
private theorem weighted_am_gm :
    ∀ {K : Nat} (w : Fin K → Nat) (x : Fin K → Rat),
      (∀ i, 0 ≤ x i) →
      rpow (finSum w : Rat) (finSum w) * finProdPow w x ≤
        rpow (finWeightedSum w x) (finSum w)
  | 0, _, _, _ => by
    unfold finSum finProdPow finWeightedSum
    simp only [rpow_zero]
    grind
  | _ + 1, w, x, hx => by
    have hih := weighted_am_gm (fun i => w i.succ) (fun i => x i.succ) (fun i => hx i.succ)
    have hP := finProdPow_nonneg (fun i => w i.succ) (fun i => x i.succ) (fun i => hx i.succ)
    have hS := finWeightedSum_nonneg (fun i => w i.succ) (fun i => x i.succ) (fun i => hx i.succ)
    have hrep := am_gm_add_rep (w 0) hP hS (hx 0) hih
    unfold finSum finProdPow finWeightedSum
    have hadd : finSum (fun i => w i.succ) + w 0 = w 0 + finSum (fun i => w i.succ) := Nat.add_comm _ _
    rw [hadd] at hrep
    have hprod : finProdPow (fun i => w i.succ) (fun i => x i.succ) * rpow (x 0) (w 0) =
        rpow (x 0) (w 0) * finProdPow (fun i => w i.succ) (fun i => x i.succ) := by grind
    have hsum : finWeightedSum (fun i => w i.succ) (fun i => x i.succ) + (w 0 : Rat) * x 0 =
        (w 0 : Rat) * x 0 + finWeightedSum (fun i => w i.succ) (fun i => x i.succ) := by grind
    rw [hprod, hsum] at hrep
    exact hrep

/-! ## Section 1: Finite-Sample Plug-In Collision Ceiling -/

/-- Active empirical alphabet size never exceeds sample count `M`. -/
theorem active_card_le_samples {K : Nat} (c : Fin K → Nat) :
    finActiveCount c ≤ finSum c := by
  induction K with
  | zero => unfold finActiveCount finSum; exact Nat.le_refl 0
  | succ k ih =>
    unfold finActiveCount finSum
    have htail := ih (fun i => c i.succ)
    split <;> omega

private theorem active_card_lt_of_collision {K : Nat} (c : Fin K → Nat)
    (hcol : ∃ i : Fin K, 2 ≤ c i) :
    finActiveCount c < finSum c := by
  induction K with
  | zero =>
    rcases hcol with ⟨i, _⟩
    exact Fin.elim0 i
  | succ k ih =>
    unfold finActiveCount finSum
    rcases hcol with ⟨i, hi⟩
    refine Fin.cases ?_ ?_ i hi
    · intro h0
      have htail := active_card_le_samples (fun j => c j.succ)
      split <;> omega
    · intro j hj
      have htail := ih (fun t => c t.succ) ⟨j, hj⟩
      split <;> omega

private theorem finProdPow_eq_finProdInvFreq (M : Nat) :
    ∀ {K : Nat} (c : Fin K → Nat),
      finProdPow c (fun i => if 0 < c i then (M : Rat) / (c i : Rat) else 0) =
      finProdInvFreq M c
  | 0, _ => rfl
  | _ + 1, c => by
    unfold finProdPow finProdInvFreq
    have htail := finProdPow_eq_finProdInvFreq M (fun i => c i.succ)
    rw [htail]
    by_cases h0 : 0 < c 0
    · simp [h0]
    · have hc0 : c 0 = 0 := by omega
      simp only [hc0, ↓reduceIte, Nat.lt_irrefl, rpow_zero, Rat.one_mul]

private theorem finWeightedSum_invFreq (M : Nat) :
    ∀ {K : Nat} (c : Fin K → Nat),
      finWeightedSum c (fun i => if 0 < c i then (M : Rat) / (c i : Rat) else 0) =
      (finActiveCount c : Rat) * (M : Rat)
  | 0, _ => by unfold finWeightedSum finActiveCount; grind
  | _ + 1, c => by
    unfold finWeightedSum finActiveCount
    have htail := finWeightedSum_invFreq M (fun i => c i.succ)
    rw [htail]
    by_cases h0 : 0 < c 0
    · simp only [h0, ↓reduceIte]
      have hne : (c 0 : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos h0)
      have hcancel : (c 0 : Rat) * ((M : Rat) / (c 0 : Rat)) = (M : Rat) := by
        have := rat_div_mul_cancel (a := (M : Rat)) hne
        grind
      rw [hcancel]
      grind
    · have hc0 : c 0 = 0 := by omega
      simp only [hc0, Nat.lt_irrefl, ↓reduceIte]
      grind

/-- Log-free Gibbs / AM-GM alphabet ceiling: `∏_{c_i > 0} (M / c_i)^(c_i) ≤ (K_active)^M`. -/
theorem plugin_entropy_le_alphabet_ceiling {K : Nat} (c : Fin K → Nat) (M : Nat)
    (hsum : finSum c = M) (hM : 0 < M) :
    finProdInvFreq M c ≤ rpow (finActiveCount c : Rat) M := by
  let x : Fin K → Rat := fun i => if 0 < c i then (M : Rat) / (c i : Rat) else 0
  have hx : ∀ i, 0 ≤ x i := by
    intro i
    dsimp only [x]
    split
    · exact rat_div_nonneg (rat_nonneg_of_nat M) (rat_nonneg_of_nat (c i))
    · decide
  have ham := weighted_am_gm c x hx
  rw [hsum, finProdPow_eq_finProdInvFreq, finWeightedSum_invFreq, rpow_mul_base] at ham
  have hMpow_pos : 0 < rpow (M : Rat) M := rpow_pos (rat_pos_of_nat_pos hM) M
  exact rat_le_of_mul_le_mul_left hMpow_pos (by grind)

/-- Log-free finite-sample plug-in entropy ceiling: `∏_{c_i > 0} (M / c_i)^(c_i) ≤ M^M`
    (exact integer/rational form of `2^(H_plug-in) ≤ M`). -/
theorem plugin_entropy_le_log2_samples {K : Nat} (c : Fin K → Nat) (M : Nat)
    (hsum : finSum c = M) (hM : 0 < M) :
    finProdInvFreq M c ≤ rpow (M : Rat) M := by
  have h1 := plugin_entropy_le_alphabet_ceiling c M hsum hM
  have hcard : finActiveCount c ≤ M := by
    rw [← hsum]; exact active_card_le_samples c
  have hcardR : (finActiveCount c : Rat) ≤ (M : Rat) := Rat.natCast_le_natCast.mpr hcard
  have h2 := rpow_le_rpow (rat_nonneg_of_nat (finActiveCount c)) hcardR M
  grind

/-- Strict ceiling inequality whenever any symbol occurs at least twice (`∃ i, 2 ≤ c i`). -/
theorem plugin_entropy_strict_lt_of_collision {K : Nat} (c : Fin K → Nat) (M : Nat)
    (hsum : finSum c = M) (hM : 0 < M) (hcol : ∃ i : Fin K, 2 ≤ c i) :
    finProdInvFreq M c < rpow (M : Rat) M := by
  have h1 := plugin_entropy_le_alphabet_ceiling c M hsum hM
  have hcard : finActiveCount c < M := by
    rw [← hsum]; exact active_card_lt_of_collision c hcol
  have hcardR : (finActiveCount c : Rat) < (M : Rat) := Rat.natCast_lt_natCast.mpr hcard
  have h2 := rpow_lt_rpow (rat_nonneg_of_nat (finActiveCount c)) hcardR hM
  grind

private theorem finProdInvFreq_nonneg (M : Nat) :
    ∀ {K : Nat} (c : Fin K → Nat), 0 ≤ finProdInvFreq M c
  | 0, _ => by unfold finProdInvFreq; decide
  | _ + 1, c => by
    unfold finProdInvFreq
    have h0 : 0 ≤ (if 0 < c 0 then rpow ((M : Rat) / (c 0 : Rat)) (c 0) else 1) := by
      split
      · exact rpow_nonneg (rat_div_nonneg (rat_nonneg_of_nat M) (rat_nonneg_of_nat (c 0))) (c 0)
      · decide
    exact Rat.mul_nonneg h0 (finProdInvFreq_nonneg M (fun i => c i.succ))

/-- Operating-point i.i.d. Gaussian Shannon RD violation at `M = 327,680` (`1024 * 2560 / 8` 8D vectors):
    proves `327680^3 < 2^55` (`log₂(M)/8 < 55/24`), `2^93 < 10^28` (`log₂(10) > 93/28`),
    `55/24 < 253/100 < (381/500) * (93/28) < R_Gaussian(15.24 dB)` (with margin
    `253/100 - 55/24 = 143/600 ≈ 0.238 bpw`), and for every empirical count vector with
    `M = 327,680` samples, `(2^(M * H_plug-in))^3 < (2^55)^M`. -/
theorem plugin_ceiling_violates_shannon_rd_327680 {K : Nat} (c : Fin K → Nat)
    (hsum : finSum c = 327680) :
    327680 ^ 3 < 2 ^ 55 ∧
    2 ^ 93 < 10 ^ 28 ∧
    ((55 : Rat) / 24 < (253 : Rat) / 100) ∧
    ((253 : Rat) / 100 < ((381 : Rat) / 500) * ((93 : Rat) / 28)) ∧
    rpow (finProdInvFreq 327680 c) 3 < rpow (rpow 2 55) 327680 := by
  have h1 : 327680 ^ 3 < 2 ^ 55 := by decide
  have h2 : 2 ^ 93 < 10 ^ 28 := by decide
  have h3 : (55 : Rat) / 24 < (253 : Rat) / 100 := by grind
  have h4 : (253 : Rat) / 100 < ((381 : Rat) / 500) * ((93 : Rat) / 28) := by grind
  refine ⟨h1, h2, h3, h4, ?_⟩
  have hceil : finProdInvFreq 327680 c ≤ rpow ((327680 : Nat) : Rat) 327680 :=
    plugin_entropy_le_log2_samples c 327680 hsum (by omega)
  have hcube : rpow (finProdInvFreq 327680 c) 3 ≤ rpow (rpow ((327680 : Nat) : Rat) 327680) 3 :=
    rpow_le_rpow (finProdInvFreq_nonneg 327680 c) hceil 3
  have hswap : rpow (rpow ((327680 : Nat) : Rat) 327680) 3 =
      rpow (rpow ((327680 : Nat) : Rat) 3) 327680 := by
    rw [rpow_mul_exp, rpow_mul_exp, Nat.mul_comm]
  have hbase : rpow ((327680 : Nat) : Rat) 3 < rpow ((2 : Nat) : Rat) 55 := by
    rw [rpow_natCast, rpow_natCast]
    exact Rat.natCast_lt_natCast.mpr h1
  have hstrict : rpow (rpow ((327680 : Nat) : Rat) 3) 327680 <
      rpow (rpow ((2 : Nat) : Rat) 55) 327680 :=
    rpow_lt_rpow (rpow_nonneg (rat_nonneg_of_nat 327680) 3) hbase (by omega)
  have h2eq : rpow ((2 : Nat) : Rat) 55 = rpow (2 : Rat) 55 := rfl
  rw [h2eq] at hstrict
  rw [hswap] at hcube
  grind

/-! ## Section 2: Exact Jacobi Theta-Series `E₈` Shell Cardinalities & Net-Rate Kill Gate -/

/-- Exact `E₈` shell cardinalities for `k = 0..10` and exact power-of-2 bit-cost lower bounds. -/
theorem e8_shell_count_exact :
    e8ShellCount 0 = 1 ∧
    e8ShellCount 1 = 240 ∧
    e8ShellCount 2 = 2160 ∧
    e8ShellCount 3 = 6720 ∧
    e8ShellCount 4 = 17520 ∧
    e8ShellCount 5 = 30240 ∧
    e8ShellCount 6 = 60480 ∧
    e8ShellCount 7 = 82560 ∧
    e8ShellCount 8 = 140400 ∧
    e8ShellCount 9 = 181680 ∧
    e8ShellCount 10 = 272160 ∧
    2 ^ 7 < e8ShellCount 1 ∧
    2 ^ 11 < e8ShellCount 2 ∧
    2 ^ 12 < e8ShellCount 3 ∧
    2 ^ 14 < e8ShellCount 4 ∧
    2 ^ 14 < e8ShellCount 5 ∧
    2 ^ 15 < e8ShellCount 6 ∧
    2 ^ 16 < e8ShellCount 7 ∧
    2 ^ 17 < e8ShellCount 8 ∧
    2 ^ 17 < e8ShellCount 9 ∧
    2 ^ 18 < e8ShellCount 10 := by
  decide

private theorem sigma3Aux_ge_one (k d : Nat) (hd : 1 ≤ d) : 1 ≤ sigma3Aux k d := by
  induction d with
  | zero => omega
  | succ m ih =>
    cases m with
    | zero =>
      change 1 ≤ (if k % 1 = 0 then 1 ^ 3 else 0) + 0
      simp only [Nat.mod_one, ↓reduceIte]
      omega
    | succ j =>
      change 1 ≤ (if k % (j + 2) = 0 then (j + 2) ^ 3 else 0) + sigma3Aux k (j + 1)
      have htail := ih (Nat.succ_pos j)
      omega

/-- General cubic lower bound `240 * k^3 ≤ N_{E₈}(2k)` for all `k ≥ 1`, and `240 * (k^3 + 1) ≤ N_{E₈}(2k)` for `k ≥ 2`. -/
theorem e8_shell_count_cubic_lower (k : Nat) (hk : 1 ≤ k) :
    240 * k ^ 3 ≤ e8ShellCount k ∧ (2 ≤ k → 240 * (k ^ 3 + 1) ≤ e8ShellCount k) := by
  cases k with
  | zero => omega
  | succ m =>
    have hdef : e8ShellCount (m + 1) = 240 * sigma3 (m + 1) := by
      unfold e8ShellCount; simp
    have hsig : sigma3 (m + 1) = (m + 1) ^ 3 + sigma3Aux (m + 1) m := by
      dsimp only [sigma3, sigma3Aux]
      simp only [Nat.mod_self, ↓reduceIte]
    rw [hdef, hsig]
    constructor
    · exact Nat.mul_le_mul_left 240 (Nat.le_add_right _ _)
    · intro hk2
      have hm1 : 1 ≤ m := by omega
      have h1 : 1 ≤ sigma3Aux (m + 1) m := sigma3Aux_ge_one (m + 1) m hm1
      exact Nat.mul_le_mul_left 240 (Nat.add_le_add_left h1 _)

/-- Exact net-rate kill-gate theorem for `EC-E8` (`g = 64` and `g = 128`) against `3.00 bpw` `L5-D8`
    and the `2.70 bpw` (`0.30 bpw` savings) Stage-0 kill gate. -/
theorem ec_e8_net_rate_exceeds_kill_gate (rawRate hdrOverhead : Rat) :
    ((27 : Rat) / 10 ≤ rawRate → (1 : Rat) / 20 ≤ hdrOverhead →
      (3 : Rat) ≤ ecE8NetRate rawRate (fp16ScaleOverhead 64) hdrOverhead) ∧
    ((269 : Rat) / 100 ≤ rawRate → (3 : Rat) / 50 ≤ hdrOverhead →
      (3 : Rat) ≤ ecE8NetRate rawRate (fp16ScaleOverhead 64) hdrOverhead) ∧
    ((269 : Rat) / 100 ≤ rawRate → (1 : Rat) / 20 ≤ hdrOverhead →
      (299 : Rat) / 100 ≤ ecE8NetRate rawRate (fp16ScaleOverhead 64) hdrOverhead ∧
      (3 : Rat) - ecE8NetRate rawRate (fp16ScaleOverhead 64) hdrOverhead < (3 : Rat) / 10) ∧
    ((269 : Rat) / 100 ≤ rawRate → (1 : Rat) / 32 ≤ hdrOverhead →
      (27 : Rat) / 10 < ecE8NetRate rawRate (fp16ScaleOverhead 128) hdrOverhead ∧
      (3 : Rat) - ecE8NetRate rawRate (fp16ScaleOverhead 128) hdrOverhead < (3 : Rat) / 10) := by
  unfold ecE8NetRate fp16ScaleOverhead
  have h64 : (16 : Rat) / ((64 : Nat) : Rat) = (1 : Rat) / 4 := by grind
  have h128 : (16 : Rat) / ((128 : Nat) : Rat) = (1 : Rat) / 8 := by grind
  rw [h64, h128]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro hr hh; grind
  · intro hr hh; grind
  · intro hr hh; constructor <;> grind
  · intro hr hh; constructor <;> grind

/-! ## Section 3: Finite-Table `Pair-tANS` Frequency-Floor Waste & Optimal-Escape Kill Gate -/

private theorem finSumWhere_partition :
    ∀ {K : Nat} (p : Fin K → Bool) (f : Fin K → Nat),
      finSumWhere p f + finSumWhere (fun i => !p i) f = finSum f
  | 0, _, _ => rfl
  | _ + 1, p, f => by
    have htail := finSumWhere_partition (fun i => p i.succ) (fun i => f i.succ)
    dsimp only [finSumWhere, finSum] at htail ⊢
    by_cases hp : p 0 = true
    · simp only [hp, Bool.not_true, Bool.false_eq_true, ↓reduceIte]; omega
    · have hp' : p 0 = false := by cases h : p 0 <;> simp [h] at hp ⊢
      simp only [hp', Bool.false_eq_true, Bool.not_false, ↓reduceIte]; omega

private theorem finCountWhere_le_finSumWhere :
    ∀ {K : Nat} (p : Fin K → Bool) (F : Fin K → Nat),
      (∀ i : Fin K, p i = true → 1 ≤ F i) →
      finCountWhere p ≤ finSumWhere p F
  | 0, _, _, _ => Nat.le_refl 0
  | _ + 1, p, F, hfloor => by
    have htail := finCountWhere_le_finSumWhere (fun i => p i.succ) (fun i => F i.succ)
      (fun i hi => hfloor i.succ hi)
    dsimp only [finCountWhere, finSumWhere, finSum] at htail ⊢
    cases hp : p 0
    · simp only [Bool.false_eq_true, ↓reduceIte]; omega
    · have h0 := hfloor 0 hp
      simp only [↓reduceIte]; omega

/-- State-space theft lemma: forcing `F_s ≥ 1` on `K_rare` low-probability symbols in an `L`-state
    tANS table steals at least `K_rare / L` of the table's state space from useful symbols. -/
theorem pair_tans_floor_waste_states {K : Nat} (L : Nat) (isRare : Fin K → Bool) (F : Fin K → Nat)
    (hL : 0 < L) (hsumF : finSum F = L)
    (hfloor : ∀ i : Fin K, isRare i = true → 1 ≤ F i) :
    finCountWhere isRare ≤ finSumWhere isRare F ∧
    finSumWhere (fun i => !isRare i) F + finCountWhere isRare ≤ L ∧
    (finSumWhere (fun i => !isRare i) F : Rat) / (L : Rat) ≤
      1 - (finCountWhere isRare : Rat) / (L : Rat) := by
  have h1 := finCountWhere_le_finSumWhere isRare F hfloor
  have hpart := finSumWhere_partition isRare F
  have h2 : finSumWhere (fun i => !isRare i) F + finCountWhere isRare ≤ L := by omega
  refine ⟨h1, h2, ?_⟩
  have h2R : (finSumWhere (fun i => !isRare i) F : Rat) + (finCountWhere isRare : Rat) ≤ (L : Rat) := by
    have := Rat.natCast_le_natCast.mpr h2
    grind
  have hL_pos : (0 : Rat) < (L : Rat) := rat_pos_of_nat_pos hL
  have hL_ne : (L : Rat) ≠ 0 := rat_ne_zero_of_pos hL_pos
  have hinv_nn : (0 : Rat) ≤ (L : Rat)⁻¹ := by grind [rat_inv_pos hL_pos]
  have hmul := Rat.mul_le_mul_of_nonneg_right h2R hinv_nn
  have hLL : (L : Rat) * (L : Rat)⁻¹ = 1 := Rat.mul_inv_cancel (L : Rat) hL_ne
  rw [Rat.div_def, Rat.div_def]
  grind

private theorem finProdCodeLen_pos (L : Nat) (hL : 0 < L) :
    ∀ {K : Nat} (p : Fin K → Bool) (c F : Fin K → Nat),
      (∀ i, p i = true → 0 < c i → 0 < F i) →
      0 < finProdCodeLen L p c F
  | 0, _, _, _, _ => by unfold finProdCodeLen; grind
  | _ + 1, p, c, F, hFpos => by
    unfold finProdCodeLen
    have htail := finProdCodeLen_pos L hL (fun i => p i.succ) (fun i => c i.succ) (fun i => F i.succ)
      (fun i hp hc => hFpos i.succ hp hc)
    cases hp : p 0
    · simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte, Rat.one_mul]
      exact htail
    · by_cases hc : 0 < c 0
      · simp only [hc, decide_true, Bool.and_self, ↓reduceIte]
        have hF0 : 0 < F 0 := hFpos 0 hp hc
        exact Rat.mul_pos (rpow_pos (rat_div_pos (rat_pos_of_nat_pos hL) (rat_pos_of_nat_pos hF0)) (c 0)) htail
      · simp only [hc, decide_false, Bool.and_false, Bool.false_eq_true, ↓reduceIte, Rat.one_mul]
        exact htail

private theorem finProdCodeLen_nonneg (L : Nat) :
    ∀ {K : Nat} (p : Fin K → Bool) (c F : Fin K → Nat),
      0 ≤ finProdCodeLen L p c F
  | 0, _, _, _ => by unfold finProdCodeLen; grind
  | _ + 1, p, c, F => by
    unfold finProdCodeLen
    have htail := finProdCodeLen_nonneg L (fun i => p i.succ) (fun i => c i.succ) (fun i => F i.succ)
    cases hp : p 0
    · simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte, Rat.one_mul]
      exact htail
    · by_cases hc : 0 < c 0
      · simp only [hc, decide_true, Bool.and_self, ↓reduceIte]
        exact Rat.mul_nonneg
          (rpow_nonneg (rat_div_nonneg (rat_nonneg_of_nat L) (rat_nonneg_of_nat (F 0))) (c 0)) htail
      · simp only [hc, decide_false, Bool.and_false, Bool.false_eq_true, ↓reduceIte, Rat.one_mul]
        exact htail

private theorem finWeightedSum_gibbs_le :
    ∀ {K : Nat} (p : Fin K → Bool) (c F : Fin K → Nat),
      finWeightedSum (fun i => if p i then c i else 0)
        (fun i => if p i && 0 < c i then (F i : Rat) / (c i : Rat) else 0) ≤
      (finSumWhere p F : Rat)
  | 0, _, _, _ => by unfold finWeightedSum finSumWhere finSum; grind
  | _ + 1, p, c, F => by
    have htail := finWeightedSum_gibbs_le (fun i => p i.succ) (fun i => c i.succ) (fun i => F i.succ)
    dsimp only [finWeightedSum, finSumWhere, finSum] at htail ⊢
    cases hp : p 0
    · simp only [Bool.false_eq_true, ↓reduceIte, Bool.false_and]
      grind
    · by_cases hc : 0 < c 0
      · simp only [hc, decide_true, Bool.and_self, ↓reduceIte]
        have hne : (c 0 : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos hc)
        have hcancel : (c 0 : Rat) * ((F 0 : Rat) / (c 0 : Rat)) = (F 0 : Rat) := by
          have := rat_div_mul_cancel (a := (F 0 : Rat)) hne
          grind
        rw [hcancel]
        grind
      · have hc0 : c 0 = 0 := by omega
        simp only [hc0, Nat.lt_irrefl, decide_false, Bool.and_false, ↓reduceIte]
        have hF0 : (0 : Rat) ≤ (F 0 : Rat) := rat_nonneg_of_nat (F 0)
        grind

private theorem finProdPow_gibbs_identity (L C_u : Nat) :
    ∀ {K : Nat} (p : Fin K → Bool) (c F : Fin K → Nat),
      (∀ i, p i = true → 0 < c i → 0 < F i) →
      finProdPow (fun i => if p i then c i else 0)
          (fun i => if p i && 0 < c i then (F i : Rat) / (c i : Rat) else 0) *
        finProdCodeLen L p c F *
        rpow (C_u : Rat) (finSumWhere p c) =
      rpow (L : Rat) (finSumWhere p c) * finProdCodeLen C_u p c c
  | 0, _, _, _, _ => by unfold finProdPow finProdCodeLen finSumWhere finSum; simp only [rpow_zero]; grind
  | _ + 1, p, c, F, hFpos => by
    have htail := finProdPow_gibbs_identity L C_u (fun i => p i.succ) (fun i => c i.succ) (fun i => F i.succ)
      (fun i hp hc => hFpos i.succ hp hc)
    dsimp only [finProdPow, finProdCodeLen, finSumWhere, finSum] at htail ⊢
    cases hp : p 0
    · simp only [Bool.false_eq_true, ↓reduceIte, Bool.false_and, Nat.zero_add, rpow_zero]
      grind
    · by_cases hc : 0 < c 0
      · simp only [hc, decide_true, Bool.and_self, ↓reduceIte]
        rw [rpow_add, rpow_add]
        have hF0 : 0 < F 0 := hFpos 0 hp hc
        have hF0_ne : (F 0 : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos hF0)
        have hc0_ne : (c 0 : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos hc)
        have hfactor :
            rpow ((F 0 : Rat) / (c 0 : Rat)) (c 0) *
            rpow ((L : Rat) / (F 0 : Rat)) (c 0) *
            rpow (C_u : Rat) (c 0) =
            rpow (L : Rat) (c 0) * rpow ((C_u : Rat) / (c 0 : Rat)) (c 0) := by
          rw [← rpow_mul_base, ← rpow_mul_base, ← rpow_mul_base]
          have hbase : ((F 0 : Rat) / (c 0 : Rat)) * ((L : Rat) / (F 0 : Rat)) * (C_u : Rat) =
              (L : Rat) * ((C_u : Rat) / (c 0 : Rat)) := by
            have hmul : (((F 0 : Rat) / (c 0 : Rat)) * ((L : Rat) / (F 0 : Rat)) * (C_u : Rat)) *
                ((c 0 : Rat) * (F 0 : Rat)) =
                ((L : Rat) * ((C_u : Rat) / (c 0 : Rat))) * ((c 0 : Rat) * (F 0 : Rat)) := by
              have hL : (((F 0 : Rat) / (c 0 : Rat)) * ((L : Rat) / (F 0 : Rat)) * (C_u : Rat)) *
                  ((c 0 : Rat) * (F 0 : Rat)) =
                  (((F 0 : Rat) / (c 0 : Rat)) * (c 0 : Rat)) *
                  (((L : Rat) / (F 0 : Rat)) * (F 0 : Rat)) * (C_u : Rat) := by grind
              have hR : ((L : Rat) * ((C_u : Rat) / (c 0 : Rat))) * ((c 0 : Rat) * (F 0 : Rat)) =
                  (L : Rat) * (((C_u : Rat) / (c 0 : Rat)) * (c 0 : Rat)) * (F 0 : Rat) := by grind
              rw [hL, hR, rat_div_mul_cancel hc0_ne, rat_div_mul_cancel hF0_ne, rat_div_mul_cancel hc0_ne]
              grind
            have hcf_ne : (c 0 : Rat) * (F 0 : Rat) ≠ 0 :=
              rat_ne_zero_of_pos (Rat.mul_pos (rat_pos_of_nat_pos hc) (rat_pos_of_nat_pos hF0))
            have h4 := congrArg (fun z => z * ((c 0 : Rat) * (F 0 : Rat))⁻¹) hmul
            simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hcf_ne, Rat.mul_one] at h4
            grind
          rw [hbase]
        have hrearr :
            (rpow ((F 0 : Rat) / (c 0 : Rat)) (c 0) *
              finProdPow (fun i => if p i.succ then c i.succ else 0)
                (fun i => if p i.succ && 0 < c i.succ then (F i.succ : Rat) / (c i.succ : Rat) else 0)) *
            (rpow ((L : Rat) / (F 0 : Rat)) (c 0) *
              finProdCodeLen L (fun i => p i.succ) (fun i => c i.succ) (fun i => F i.succ)) *
            (rpow (C_u : Rat) (c 0) * rpow (C_u : Rat) (finSum (fun i => if p i.succ then c i.succ else 0))) =
            (rpow ((F 0 : Rat) / (c 0 : Rat)) (c 0) * rpow ((L : Rat) / (F 0 : Rat)) (c 0) *
              rpow (C_u : Rat) (c 0)) *
            (finProdPow (fun i => if p i.succ then c i.succ else 0)
              (fun i => if p i.succ && 0 < c i.succ then (F i.succ : Rat) / (c i.succ : Rat) else 0) *
             finProdCodeLen L (fun i => p i.succ) (fun i => c i.succ) (fun i => F i.succ) *
             rpow (C_u : Rat) (finSum (fun i => if p i.succ then c i.succ else 0))) := by grind
        rw [hrearr, hfactor, htail]
        grind
      · have hc0 : c 0 = 0 := by omega
        simp only [hc0, Nat.lt_irrefl, decide_false, Bool.and_false, ↓reduceIte, Nat.zero_add, rpow_zero]
        grind

private theorem finProdInvFreq_pos (M : Nat) (hM : 0 < M) :
    ∀ {K : Nat} (c : Fin K → Nat), 0 < finProdInvFreq M c
  | 0, _ => by unfold finProdInvFreq; grind
  | _ + 1, c => by
    unfold finProdInvFreq
    have htail := finProdInvFreq_pos M hM (fun i => c i.succ)
    by_cases h0 : 0 < c 0
    · simp only [h0, ↓reduceIte]
      exact Rat.mul_pos (rpow_pos (rat_div_pos (rat_pos_of_nat_pos hM) (rat_pos_of_nat_pos h0)) (c 0)) htail
    · simp only [h0, ↓reduceIte, Rat.one_mul]
      exact htail

private theorem finProdCodeLen_partition (L : Nat) :
    ∀ {K : Nat} (p : Fin K → Bool) (c F : Fin K → Nat),
      finProdCodeLen L (fun _ => true) c F =
      finProdCodeLen L p c F * finProdCodeLen L (fun i => !p i) c F
  | 0, _, _, _ => by unfold finProdCodeLen; grind
  | _ + 1, p, c, F => by
    have htail := finProdCodeLen_partition L (fun i => p i.succ) (fun i => c i.succ) (fun i => F i.succ)
    dsimp only [finProdCodeLen] at htail ⊢
    by_cases hp : p 0 = true
    · simp only [hp, Bool.not_true, Bool.true_and, Bool.false_and, Bool.false_eq_true, ↓reduceIte, Rat.one_mul]
      rw [htail]; grind
    · have hp' : p 0 = false := by cases h : p 0 <;> simp [h] at hp ⊢
      simp only [hp', Bool.not_false, Bool.true_and, Bool.false_and, Bool.false_eq_true, ↓reduceIte, Rat.one_mul]
      rw [htail]; grind

private theorem finProdCodeLen_all_eq_invFreq (M : Nat) :
    ∀ {K : Nat} (c : Fin K → Nat),
      finProdCodeLen M (fun _ => true) c c = finProdInvFreq M c
  | 0, _ => rfl
  | _ + 1, c => by
    have htail := finProdCodeLen_all_eq_invFreq M (fun i => c i.succ)
    dsimp only [finProdCodeLen, finProdInvFreq] at htail ⊢
    simp only [Bool.true_and]
    by_cases h0 : 0 < c 0 <;> simp [h0, htail]

private theorem finProdCodeLen_nat_scale (A B : Nat) (hB : 0 < B) :
    ∀ {K : Nat} (p : Fin K → Bool) (c F : Fin K → Nat),
      rpow ((A : Rat) / (B : Rat)) (finSumWhere p c) * finProdCodeLen B p c F =
      finProdCodeLen A p c F
  | 0, _, _, _ => by unfold finSumWhere finSum finProdCodeLen; simp only [rpow_zero]; grind
  | _ + 1, p, c, F => by
    have htail := finProdCodeLen_nat_scale A B hB (fun i => p i.succ) (fun i => c i.succ) (fun i => F i.succ)
    dsimp only [finSumWhere, finSum, finProdCodeLen] at htail ⊢
    have hBne : (B : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos hB)
    cases hp : p 0
    · simp only [Bool.false_eq_true, Bool.false_and, ↓reduceIte, Nat.zero_add, Rat.one_mul]
      exact htail
    · by_cases hc : 0 < c 0
      · simp only [hc, decide_true, Bool.and_self, ↓reduceIte]
        rw [rpow_add]
        have hbase : ((A : Rat) / (B : Rat)) * ((B : Rat) / (F 0 : Rat)) = (A : Rat) / (F 0 : Rat) := by
          rw [Rat.div_def, Rat.div_def, Rat.div_def]
          have : (A : Rat) * (B : Rat)⁻¹ * ((B : Rat) * (F 0 : Rat)⁻¹) =
              (A : Rat) * ((B : Rat)⁻¹ * (B : Rat)) * (F 0 : Rat)⁻¹ := by grind
          rw [this, Rat.inv_mul_cancel _ hBne, Rat.mul_one]
        have hstep : rpow ((A : Rat) / (B : Rat)) (c 0) * rpow ((B : Rat) / (F 0 : Rat)) (c 0) =
            rpow ((A : Rat) / (F 0 : Rat)) (c 0) := by
          rw [← rpow_mul_base, hbase]
        have hrearr :
            rpow ((A : Rat) / (B : Rat)) (c 0) *
              rpow ((A : Rat) / (B : Rat)) (finSum (fun i => if p i.succ = true then c i.succ else 0)) *
              (rpow ((B : Rat) / (F 0 : Rat)) (c 0) *
                finProdCodeLen B (fun i => p i.succ) (fun i => c i.succ) (fun i => F i.succ)) =
            (rpow ((A : Rat) / (B : Rat)) (c 0) * rpow ((B : Rat) / (F 0 : Rat)) (c 0)) *
            (rpow ((A : Rat) / (B : Rat)) (finSum (fun i => if p i.succ = true then c i.succ else 0)) *
              finProdCodeLen B (fun i => p i.succ) (fun i => c i.succ) (fun i => F i.succ)) := by grind
        rw [hrearr, hstep, htail]
      · have hc0 : c 0 = 0 := by omega
        simp only [hc0, Nat.lt_irrefl, decide_false, Bool.and_false, Bool.false_eq_true, ↓reduceIte, Nat.zero_add, Rat.one_mul]
        exact htail

/-- Subset Shannon-Gibbs inequality via weighted AM-GM:
    `(L / L_p)^(C_p) * ∏_{p i} (C_p / c_i)^(c_i) ≤ ∏_{p i} (L / F_i)^(c_i)`. -/
private theorem gibbs_subset_bound {K : Nat} (L : Nat) (p : Fin K → Bool) (c F : Fin K → Nat)
    (hL : 0 < L)
    (hLp : 0 < finSumWhere p F)
    (hFpos : ∀ i : Fin K, p i = true → 0 < c i → 0 < F i) :
    rpow ((L : Rat) / (finSumWhere p F : Rat)) (finSumWhere p c) *
      finProdCodeLen (finSumWhere p c) p c c ≤
    finProdCodeLen L p c F := by
  let C_p := finSumWhere p c
  let L_p := finSumWhere p F
  let w : Fin K → Nat := fun i => if p i then c i else 0
  let x : Fin K → Rat := fun i => if p i && 0 < c i then (F i : Rat) / (c i : Rat) else 0
  have hx : ∀ i, 0 ≤ x i := by
    intro i
    dsimp only [x]
    split
    · exact rat_div_nonneg (rat_nonneg_of_nat (F i)) (rat_nonneg_of_nat (c i))
    · grind
  have ham := weighted_am_gm w x hx
  have hsumw : finSum w = C_p := rfl
  rw [hsumw] at ham
  have hws_le : finWeightedSum w x ≤ (L_p : Rat) := finWeightedSum_gibbs_le p c F
  have hpow_ws : rpow (finWeightedSum w x) C_p ≤ rpow (L_p : Rat) C_p :=
    rpow_le_rpow (finWeightedSum_nonneg w x hx) hws_le C_p
  have ham' : rpow (C_p : Rat) C_p * finProdPow w x ≤ rpow (L_p : Rat) C_p := by grind
  have hcode_pos : 0 < finProdCodeLen L p c F := finProdCodeLen_pos L hL p c F hFpos
  have hmul := Rat.mul_le_mul_of_nonneg_right ham' (by grind : 0 ≤ finProdCodeLen L p c F)
  have hid := finProdPow_gibbs_identity L C_p p c F hFpos
  have hlhs : rpow (C_p : Rat) C_p * finProdPow w x * finProdCodeLen L p c F =
      rpow (L : Rat) C_p * finProdCodeLen C_p p c c := by
    rw [← hid]; grind
  rw [hlhs] at hmul
  have hLp_posR : (0 : Rat) < (L_p : Rat) := rat_pos_of_nat_pos hLp
  have hLp_ne : (L_p : Rat) ≠ 0 := rat_ne_zero_of_pos hLp_posR
  have hLpPow_pos : 0 < rpow (L_p : Rat) C_p := rpow_pos hLp_posR C_p
  have hLpPow_ne : rpow (L_p : Rat) C_p ≠ 0 := rat_ne_zero_of_pos hLpPow_pos
  have hinv_nn : 0 ≤ (rpow (L_p : Rat) C_p)⁻¹ := by grind [rat_inv_pos hLpPow_pos]
  have hdiv := Rat.mul_le_mul_of_nonneg_left hmul hinv_nn
  have hdivL : (rpow (L_p : Rat) C_p)⁻¹ * (rpow (L : Rat) C_p * finProdCodeLen C_p p c c) =
      rpow ((L : Rat) / (L_p : Rat)) C_p * finProdCodeLen C_p p c c := by
    rw [rpow_div (L : Rat) (L_p : Rat) hLp_ne C_p, Rat.div_def]
    grind
  have hdivR : (rpow (L_p : Rat) C_p)⁻¹ * (rpow (L_p : Rat) C_p * finProdCodeLen L p c F) =
      finProdCodeLen L p c F := by
    rw [← Rat.mul_assoc, Rat.inv_mul_cancel _ hLpPow_ne, Rat.one_mul]
  rw [hdivL, hdivR] at hdiv
  exact hdiv

/-- Two-term weighted rational AM-GM derived directly from `am_gm_add_rep`. -/
private theorem two_term_am_gm (n1 n2 : Nat) {x1 x2 : Rat} (hx1 : 0 ≤ x1) (hx2 : 0 ≤ x2) :
    rpow ((n1 + n2 : Nat) : Rat) (n1 + n2) * (rpow x1 n1 * rpow x2 n2) ≤
    rpow ((n1 : Rat) * x1 + (n2 : Rat) * x2) (n1 + n2) := by
  have h0 : rpow ((0 : Nat) : Rat) 0 * (1 : Rat) ≤ rpow (0 : Rat) 0 := by
    simp only [rpow_zero]; grind
  have h1 := am_gm_add_rep n1 (by grind : (0 : Rat) ≤ 1) (by grind : (0 : Rat) ≤ 0) hx1 h0
  rw [Nat.zero_add, Rat.one_mul, Rat.zero_add] at h1
  have hS1 : 0 ≤ (n1 : Rat) * x1 := Rat.mul_nonneg (rat_nonneg_of_nat n1) hx1
  exact am_gm_add_rep n2 (rpow_nonneg hx1 n1) hS1 hx2 h1

/-- Pure-kernel log-free monotonicity of binary KL divergence in `q` when `p ≥ q_0 ≥ q`:
    for `L_u + L_r = L`, `K_r ≤ L_r`, `0 < L_u`, `0 < K_r`, `C_u + C_r = M > 0`, and
    `M * (L - K_r) ≤ C_u * L`, we have `L_u^(C_u) * L_r^(C_r) ≤ (L - K_r)^(C_u) * K_r^(C_r)`. -/
private theorem binary_kl_denom_le (C_u C_r M L L_u L_r K_r : Nat)
    (hC : C_u + C_r = M) (hM : 0 < M)
    (hL : L_u + L_r = L) (hKr_pos : 0 < K_r) (hLu_pos : 0 < L_u)
    (hKr_le : K_r ≤ L_r)
    (hBind : M * (L - K_r) ≤ C_u * L) :
    rpow (L_u : Rat) C_u * rpow (L_r : Rat) C_r ≤
    rpow ((L - K_r : Nat) : Rat) C_u * rpow (K_r : Rat) C_r := by
  have hLK_pos : 0 < L - K_r := by omega
  have hLK_posR : (0 : Rat) < ((L - K_r : Nat) : Rat) := rat_pos_of_nat_pos hLK_pos
  have hKr_posR : (0 : Rat) < (K_r : Rat) := rat_pos_of_nat_pos hKr_pos
  have hLK_ne : ((L - K_r : Nat) : Rat) ≠ 0 := rat_ne_zero_of_pos hLK_posR
  have hKr_ne : (K_r : Rat) ≠ 0 := rat_ne_zero_of_pos hKr_posR
  let x1 : Rat := (L_u : Rat) / ((L - K_r : Nat) : Rat)
  let x2 : Rat := (L_r : Rat) / (K_r : Rat)
  have hx1 : 0 ≤ x1 := rat_div_nonneg (rat_nonneg_of_nat L_u) (rat_nonneg_of_nat (L - K_r))
  have hx2 : 0 ≤ x2 := rat_div_nonneg (rat_nonneg_of_nat L_r) (rat_nonneg_of_nat K_r)
  have ham := two_term_am_gm C_u C_r hx1 hx2
  rw [hC] at ham
  -- Prove weighted sum `C_u * x1 + C_r * x2 ≤ M` by clearing positive denominator `(L - K_r) * K_r`
  have hsum_le : (C_u : Rat) * x1 + (C_r : Rat) * x2 ≤ (M : Rat) := by
    have hden_pos : 0 < ((L - K_r : Nat) : Rat) * (K_r : Rat) := Rat.mul_pos hLK_posR hKr_posR
    apply rat_le_of_mul_le_mul_right hden_pos
    have hLexpand : ((C_u : Rat) * x1 + (C_r : Rat) * x2) * (((L - K_r : Nat) : Rat) * (K_r : Rat)) =
        (C_u : Rat) * (L_u : Rat) * (K_r : Rat) + (C_r : Rat) * (L_r : Rat) * ((L - K_r : Nat) : Rat) := by
      dsimp only [x1, x2]
      have h1 : (C_u : Rat) * ((L_u : Rat) / ((L - K_r : Nat) : Rat)) *
          (((L - K_r : Nat) : Rat) * (K_r : Rat)) =
          (C_u : Rat) * (((L_u : Rat) / ((L - K_r : Nat) : Rat)) * ((L - K_r : Nat) : Rat)) * (K_r : Rat) := by grind
      have h2 : (C_r : Rat) * ((L_r : Rat) / (K_r : Rat)) *
          (((L - K_r : Nat) : Rat) * (K_r : Rat)) =
          (C_r : Rat) * (((L_r : Rat) / (K_r : Rat)) * (K_r : Rat)) * ((L - K_r : Nat) : Rat) := by grind
      have hdist : ((C_u : Rat) * ((L_u : Rat) / ((L - K_r : Nat) : Rat)) +
          (C_r : Rat) * ((L_r : Rat) / (K_r : Rat))) * (((L - K_r : Nat) : Rat) * (K_r : Rat)) =
          (C_u : Rat) * ((L_u : Rat) / ((L - K_r : Nat) : Rat)) * (((L - K_r : Nat) : Rat) * (K_r : Rat)) +
          (C_r : Rat) * ((L_r : Rat) / (K_r : Rat)) * (((L - K_r : Nat) : Rat) * (K_r : Rat)) := by grind
      rw [hdist, h1, h2, rat_div_mul_cancel hLK_ne, rat_div_mul_cancel hKr_ne]
    rw [hLexpand]
    -- `C_u * L_u * K_r + C_r * L_r * (L - K_r) ≤ M * (L - K_r) * K_r`
    -- Since `L_r = K_r + d` and `L_u + d = L - K_r` where `d = L_r - K_r`,
    -- RHS - LHS = d * (C_u * K_r - C_r * (L - K_r)) ≥ 0 because `M * (L - K_r) ≤ C_u * L`!
    have hnat_ineq : C_r * (L - K_r) ≤ C_u * K_r := by
      have hmul1 : (C_u + C_r) * (L - K_r) ≤ C_u * L := by rw [hC]; exact hBind
      have hLsplit : L = (L - K_r) + K_r := by omega
      have hmul2 : C_u * L = C_u * (L - K_r) + C_u * K_r := by
        conv => lhs; rw [hLsplit]
        exact Nat.mul_add C_u (L - K_r) K_r
      have hmul3 : (C_u + C_r) * (L - K_r) = C_u * (L - K_r) + C_r * (L - K_r) :=
        Nat.add_mul C_u C_r (L - K_r)
      omega
    have hnat_R : (C_r : Rat) * ((L - K_r : Nat) : Rat) ≤ (C_u : Rat) * (K_r : Rat) := by
      have := Rat.natCast_le_natCast.mpr hnat_ineq
      grind
    let d : Nat := L_r - K_r
    have hd_nn : (0 : Rat) ≤ (d : Rat) := rat_nonneg_of_nat d
    have hLr_eq : (L_r : Rat) = (K_r : Rat) + (d : Rat) := by
      have : L_r = K_r + d := by omega
      have := congrArg (fun n : Nat => (n : Rat)) this
      grind
    have hLu_eq : (L_u : Rat) = ((L - K_r : Nat) : Rat) - (d : Rat) := by
      have : L_u + d = L - K_r := by omega
      have := congrArg (fun n : Nat => (n : Rat)) this
      grind
    have hM_eq : (M : Rat) = (C_u : Rat) + (C_r : Rat) := by
      have := congrArg (fun n : Nat => (n : Rat)) hC
      grind
    have hgap : (0 : Rat) ≤ (d : Rat) * ((C_u : Rat) * (K_r : Rat) - (C_r : Rat) * ((L - K_r : Nat) : Rat)) :=
      Rat.mul_nonneg hd_nn (by grind)
    rw [hLr_eq, hLu_eq, hM_eq]
    grind
  have hS_nn : 0 ≤ (C_u : Rat) * x1 + (C_r : Rat) * x2 := by
    have h1 := Rat.mul_nonneg (rat_nonneg_of_nat C_u) hx1
    have h2 := Rat.mul_nonneg (rat_nonneg_of_nat C_r) hx2
    grind
  have hpow_le := rpow_le_rpow hS_nn hsum_le M
  have hchain : rpow (M : Rat) M * (rpow x1 C_u * rpow x2 C_r) ≤ rpow (M : Rat) M * 1 := by grind
  have hprod_le1 : rpow x1 C_u * rpow x2 C_r ≤ 1 :=
    rat_le_of_mul_le_mul_left (rpow_pos (rat_pos_of_nat_pos hM) M) hchain
  dsimp only [x1, x2] at hprod_le1
  rw [rpow_div (L_u : Rat) ((L - K_r : Nat) : Rat) hLK_ne C_u,
      rpow_div (L_r : Rat) (K_r : Rat) hKr_ne C_r] at hprod_le1
  have hD_pos : 0 < rpow ((L - K_r : Nat) : Rat) C_u * rpow (K_r : Rat) C_r :=
    Rat.mul_pos (rpow_pos hLK_posR C_u) (rpow_pos hKr_posR C_r)
  have hD1_ne : rpow ((L - K_r : Nat) : Rat) C_u ≠ 0 := rat_ne_zero_of_pos (rpow_pos hLK_posR C_u)
  have hD2_ne : rpow (K_r : Rat) C_r ≠ 0 := rat_ne_zero_of_pos (rpow_pos hKr_posR C_r)
  have hmul := Rat.mul_le_mul_of_nonneg_right hprod_le1 (by grind : 0 ≤ rpow ((L - K_r : Nat) : Rat) C_u * rpow (K_r : Rat) C_r)
  have hLsimp :
      (rpow (L_u : Rat) C_u / rpow ((L - K_r : Nat) : Rat) C_u *
        (rpow (L_r : Rat) C_r / rpow (K_r : Rat) C_r)) *
      (rpow ((L - K_r : Nat) : Rat) C_u * rpow (K_r : Rat) C_r) =
      rpow (L_u : Rat) C_u * rpow (L_r : Rat) C_r := by
    have : (rpow (L_u : Rat) C_u / rpow ((L - K_r : Nat) : Rat) C_u *
        (rpow (L_r : Rat) C_r / rpow (K_r : Rat) C_r)) *
      (rpow ((L - K_r : Nat) : Rat) C_u * rpow (K_r : Rat) C_r) =
      ((rpow (L_u : Rat) C_u / rpow ((L - K_r : Nat) : Rat) C_u) * rpow ((L - K_r : Nat) : Rat) C_u) *
      ((rpow (L_r : Rat) C_r / rpow (K_r : Rat) C_r) * rpow (K_r : Rat) C_r) := by grind
    rw [this, rat_div_mul_cancel hD1_ne, rat_div_mul_cancel hD2_ne]
  rw [hLsimp, Rat.one_mul] at hmul
  exact hmul

/-- Exact full-alphabet log-free KL divergence floor-waste theorem:
    when `K_rare > 0` rare symbols are each forced `F_i ≥ 1` in an `L`-state tANS table and their
    combined empirical mass satisfies the binding inequality `P_u ≥ 1 - K_rare / L`
    (`M * (L - K_rare) ≤ C_u * L`), the FULL-ALPHABET exponentiated tANS code length exceeds
    the FULL-ALPHABET exponentiated Shannon entropy `finProdInvFreq M c` by at least
    `2^(M * D_KL(Bern(C_u / M) || Bern((L - K_rare) / L)))`. -/
theorem pair_tans_floor_waste {K : Nat} (M L : Nat) (isRare : Fin K → Bool)
    (c F : Fin K → Nat)
    (hsumc : finSum c = M)
    (hM : 0 < M)
    (hsumF : finSum F = L)
    (hfloor : ∀ i : Fin K, isRare i = true → 1 ≤ F i)
    (hKr_pos : 0 < finCountWhere isRare)
    (hLu : 0 < finSumWhere (fun i => !isRare i) F)
    (hFpos : ∀ i : Fin K, 0 < c i → 0 < F i)
    (hBind : M * (L - finCountWhere isRare) ≤ finSumWhere (fun i => !isRare i) c * L) :
    rpow (((finSumWhere (fun i => !isRare i) c : Rat) * (L : Rat)) /
          ((M : Rat) * ((L - finCountWhere isRare : Nat) : Rat)))
         (finSumWhere (fun i => !isRare i) c) *
    rpow (((finSumWhere isRare c : Rat) * (L : Rat)) /
          ((M : Rat) * (finCountWhere isRare : Rat)))
         (finSumWhere isRare c) *
    finProdInvFreq M c ≤
    finProdCodeLen L (fun _ => true) c F := by
  let isUseful : Fin K → Bool := fun i => !isRare i
  let C_u := finSumWhere isUseful c
  let C_r := finSumWhere isRare c
  let L_u := finSumWhere isUseful F
  let L_r := finSumWhere isRare F
  let K_r := finCountWhere isRare
  have hpartC : finSumWhere isRare c + finSumWhere (fun i => !isRare i) c = M := by
    rw [finSumWhere_partition isRare c, hsumc]
  have hpartF : finSumWhere isRare F + finSumWhere (fun i => !isRare i) F = L := by
    rw [finSumWhere_partition isRare F, hsumF]
  have hKr_le : finCountWhere isRare ≤ finSumWhere isRare F :=
    finCountWhere_le_finSumWhere isRare F hfloor
  have hLr_pos : 0 < finSumWhere isRare F := by omega
  have hL_pos : 0 < L := by omega
  have hLK_pos : 0 < L - finCountWhere isRare := by omega
  -- Apply `gibbs_subset_bound` separately on `U = !isRare` and `R = isRare`
  have hU := gibbs_subset_bound L (fun i => !isRare i) c F hL_pos hLu
    (fun i _ hc => hFpos i hc)
  have hR := gibbs_subset_bound L isRare c F hL_pos hLr_pos
    (fun i _ hc => hFpos i hc)
  -- Rescale `finProdCodeLen C_u (!isRare) c c` and `finProdCodeLen C_r isRare c c` to base `M`
  have hscaleU := finProdCodeLen_nat_scale C_u M hM (fun i => !isRare i) c c
  have hscaleR := finProdCodeLen_nat_scale C_r M hM isRare c c
  rw [← hscaleU] at hU
  rw [← hscaleR] at hR
  have hM_ne : (M : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos hM)
  have hLu_ne : (L_u : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos hLu)
  have hLr_ne : (L_r : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos hLr_pos)
  have hcombU :
      rpow ((L : Rat) / (L_u : Rat)) C_u * rpow ((C_u : Rat) / (M : Rat)) C_u =
      rpow (((C_u : Rat) * (L : Rat)) / ((M : Rat) * (L_u : Rat))) C_u := by
    rw [← rpow_mul_base]
    have hbase : ((L : Rat) / (L_u : Rat)) * ((C_u : Rat) / (M : Rat)) =
        ((C_u : Rat) * (L : Rat)) / ((M : Rat) * (L_u : Rat)) := by
      have hMLu_ne : (M : Rat) * (L_u : Rat) ≠ 0 :=
        rat_ne_zero_of_pos (Rat.mul_pos (rat_pos_of_nat_pos hM) (rat_pos_of_nat_pos hLu))
      have hmul : (((L : Rat) / (L_u : Rat)) * ((C_u : Rat) / (M : Rat))) * ((M : Rat) * (L_u : Rat)) =
          (((C_u : Rat) * (L : Rat)) / ((M : Rat) * (L_u : Rat))) * ((M : Rat) * (L_u : Rat)) := by
        rw [rat_div_mul_cancel hMLu_ne]
        have : (((L : Rat) / (L_u : Rat)) * ((C_u : Rat) / (M : Rat))) * ((M : Rat) * (L_u : Rat)) =
            (((L : Rat) / (L_u : Rat)) * (L_u : Rat)) * (((C_u : Rat) / (M : Rat)) * (M : Rat)) := by grind
        rw [this, rat_div_mul_cancel hLu_ne, rat_div_mul_cancel hM_ne]; grind
      have h4 := congrArg (fun z => z * ((M : Rat) * (L_u : Rat))⁻¹) hmul
      simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hMLu_ne, Rat.mul_one] at h4
      grind
    rw [hbase]
  have hcombR :
      rpow ((L : Rat) / (L_r : Rat)) C_r * rpow ((C_r : Rat) / (M : Rat)) C_r =
      rpow (((C_r : Rat) * (L : Rat)) / ((M : Rat) * (L_r : Rat))) C_r := by
    rw [← rpow_mul_base]
    have hbase : ((L : Rat) / (L_r : Rat)) * ((C_r : Rat) / (M : Rat)) =
        ((C_r : Rat) * (L : Rat)) / ((M : Rat) * (L_r : Rat)) := by
      have hMLr_ne : (M : Rat) * (L_r : Rat) ≠ 0 :=
        rat_ne_zero_of_pos (Rat.mul_pos (rat_pos_of_nat_pos hM) (rat_pos_of_nat_pos hLr_pos))
      have hmul : (((L : Rat) / (L_r : Rat)) * ((C_r : Rat) / (M : Rat))) * ((M : Rat) * (L_r : Rat)) =
          (((C_r : Rat) * (L : Rat)) / ((M : Rat) * (L_r : Rat))) * ((M : Rat) * (L_r : Rat)) := by
        rw [rat_div_mul_cancel hMLr_ne]
        have : (((L : Rat) / (L_r : Rat)) * ((C_r : Rat) / (M : Rat))) * ((M : Rat) * (L_r : Rat)) =
            (((L : Rat) / (L_r : Rat)) * (L_r : Rat)) * (((C_r : Rat) / (M : Rat)) * (M : Rat)) := by grind
        rw [this, rat_div_mul_cancel hLr_ne, rat_div_mul_cancel hM_ne]; grind
      have h4 := congrArg (fun z => z * ((M : Rat) * (L_r : Rat))⁻¹) hmul
      simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hMLr_ne, Rat.mul_one] at h4
      grind
    rw [hbase]
  have hU' : rpow (((C_u : Rat) * (L : Rat)) / ((M : Rat) * (L_u : Rat))) C_u *
      finProdCodeLen M (fun i => !isRare i) c c ≤ finProdCodeLen L (fun i => !isRare i) c F := by
    rw [← hcombU, Rat.mul_assoc]; exact hU
  have hR' : rpow (((C_r : Rat) * (L : Rat)) / ((M : Rat) * (L_r : Rat))) C_r *
      finProdCodeLen M isRare c c ≤ finProdCodeLen L isRare c F := by
    rw [← hcombR, Rat.mul_assoc]; exact hR
  -- Multiply the `U` and `R` bounds
  have hU_lhs_nn : 0 ≤ rpow (((C_u : Rat) * (L : Rat)) / ((M : Rat) * (L_u : Rat))) C_u *
      finProdCodeLen M (fun i => !isRare i) c c :=
    Rat.mul_nonneg
      (rpow_nonneg (rat_div_nonneg (Rat.mul_nonneg (rat_nonneg_of_nat C_u) (rat_nonneg_of_nat L))
        (Rat.mul_nonneg (rat_nonneg_of_nat M) (rat_nonneg_of_nat L_u))) C_u)
      (finProdCodeLen_nonneg M (fun i => !isRare i) c c)
  have hR_rhs_nn : 0 ≤ finProdCodeLen L isRare c F := finProdCodeLen_nonneg L isRare c F
  have hprod1 := Rat.mul_le_mul_of_nonneg_right hU' hR_rhs_nn
  have hprod2 := Rat.mul_le_mul_of_nonneg_left hR' hU_lhs_nn
  have hpart_all := finProdCodeLen_partition L isRare c F
  have hpart_ent := finProdCodeLen_partition M isRare c c
  rw [finProdCodeLen_all_eq_invFreq M c] at hpart_ent
  have hboth :
      rpow (((C_u : Rat) * (L : Rat)) / ((M : Rat) * (L_u : Rat))) C_u *
      rpow (((C_r : Rat) * (L : Rat)) / ((M : Rat) * (L_r : Rat))) C_r *
      finProdInvFreq M c ≤
      finProdCodeLen L (fun _ => true) c F := by
    rw [hpart_all, hpart_ent]
    have hrearr :
        rpow (((C_u : Rat) * (L : Rat)) / ((M : Rat) * (L_u : Rat))) C_u *
        rpow (((C_r : Rat) * (L : Rat)) / ((M : Rat) * (L_r : Rat))) C_r *
        (finProdCodeLen M isRare c c * finProdCodeLen M (fun i => !isRare i) c c) =
        (rpow (((C_u : Rat) * (L : Rat)) / ((M : Rat) * (L_u : Rat))) C_u *
          finProdCodeLen M (fun i => !isRare i) c c) *
        (rpow (((C_r : Rat) * (L : Rat)) / ((M : Rat) * (L_r : Rat))) C_r *
          finProdCodeLen M isRare c c) := by grind
    rw [hrearr]
    have hcomm : finProdCodeLen L isRare c F * finProdCodeLen L (fun i => !isRare i) c F =
        finProdCodeLen L (fun i => !isRare i) c F * finProdCodeLen L isRare c F := by grind
    rw [hcomm]
    grind
  -- Replace `(L_u, L_r)` with `(L - K_r, K_r)` using `binary_kl_denom_le`
  have hden_le := binary_kl_denom_le C_u C_r M L L_u L_r K_r
    (by dsimp only [C_u, C_r, isUseful]; omega) hM
    (by dsimp only [L_u, L_r, isUseful]; omega) hKr_pos hLu hKr_le hBind
  have hkl_mono :
      rpow (((C_u : Rat) * (L : Rat)) / ((M : Rat) * ((L - K_r : Nat) : Rat))) C_u *
      rpow (((C_r : Rat) * (L : Rat)) / ((M : Rat) * (K_r : Rat))) C_r ≤
      rpow (((C_u : Rat) * (L : Rat)) / ((M : Rat) * (L_u : Rat))) C_u *
      rpow (((C_r : Rat) * (L : Rat)) / ((M : Rat) * (L_r : Rat))) C_r := by
    have hLK_ne : ((L - K_r : Nat) : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos hLK_pos)
    have hKr_ne : (K_r : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos hKr_pos)
    have hMLK_ne : (M : Rat) * ((L - K_r : Nat) : Rat) ≠ 0 :=
      rat_ne_zero_of_pos (Rat.mul_pos (rat_pos_of_nat_pos hM) (rat_pos_of_nat_pos hLK_pos))
    have hMKr_ne : (M : Rat) * (K_r : Rat) ≠ 0 :=
      rat_ne_zero_of_pos (Rat.mul_pos (rat_pos_of_nat_pos hM) (rat_pos_of_nat_pos hKr_pos))
    have hMLu_ne : (M : Rat) * (L_u : Rat) ≠ 0 :=
      rat_ne_zero_of_pos (Rat.mul_pos (rat_pos_of_nat_pos hM) (rat_pos_of_nat_pos hLu))
    have hMLr_ne : (M : Rat) * (L_r : Rat) ≠ 0 :=
      rat_ne_zero_of_pos (Rat.mul_pos (rat_pos_of_nat_pos hM) (rat_pos_of_nat_pos hLr_pos))
    rw [rpow_div _ _ hMLK_ne C_u, rpow_div _ _ hMKr_ne C_r,
        rpow_div _ _ hMLu_ne C_u, rpow_div _ _ hMLr_ne C_r,
        rpow_mul_base (M : Rat) ((L - K_r : Nat) : Rat) C_u,
        rpow_mul_base (M : Rat) (K_r : Rat) C_r,
        rpow_mul_base (M : Rat) (L_u : Rat) C_u,
        rpow_mul_base (M : Rat) (L_r : Rat) C_r]
    have hnum_nn : 0 ≤ rpow ((C_u : Rat) * (L : Rat)) C_u * rpow ((C_r : Rat) * (L : Rat)) C_r :=
      Rat.mul_nonneg
        (rpow_nonneg (Rat.mul_nonneg (rat_nonneg_of_nat C_u) (rat_nonneg_of_nat L)) C_u)
        (rpow_nonneg (Rat.mul_nonneg (rat_nonneg_of_nat C_r) (rat_nonneg_of_nat L)) C_r)
    have hMpow_pos : 0 < rpow (M : Rat) C_u * rpow (M : Rat) C_r :=
      Rat.mul_pos (rpow_pos (rat_pos_of_nat_pos hM) C_u) (rpow_pos (rat_pos_of_nat_pos hM) C_r)
    have hdenL_pos : 0 < (rpow (M : Rat) C_u * rpow (M : Rat) C_r) * (rpow (L_u : Rat) C_u * rpow (L_r : Rat) C_r) :=
      Rat.mul_pos hMpow_pos (Rat.mul_pos (rpow_pos (rat_pos_of_nat_pos hLu) C_u) (rpow_pos (rat_pos_of_nat_pos hLr_pos) C_r))
    have hden_scaled :
        (rpow (M : Rat) C_u * rpow (M : Rat) C_r) * (rpow (L_u : Rat) C_u * rpow (L_r : Rat) C_r) ≤
        (rpow (M : Rat) C_u * rpow (M : Rat) C_r) * (rpow ((L - K_r : Nat) : Rat) C_u * rpow (K_r : Rat) C_r) :=
      Rat.mul_le_mul_of_nonneg_left hden_le (by grind)
    have hdiv_step := rat_div_le_div_of_le_left hnum_nn hdenL_pos hden_scaled
    have hsimp_pair : ∀ (a b c d : Rat), b ≠ 0 → d ≠ 0 → (a / b) * (c / d) = (a * c) / (b * d) := by
      intro a b c d hb hd
      have hbd : b * d ≠ 0 := by
        intro h0
        have := congrArg (fun z => b⁻¹ * z) h0
        rw [← Rat.mul_assoc, Rat.inv_mul_cancel b hb, Rat.one_mul, Rat.mul_zero] at this
        exact hd this
      have hmul : ((a / b) * (c / d)) * (b * d) = ((a * c) / (b * d)) * (b * d) := by
        rw [rat_div_mul_cancel hbd]
        have : (a / b) * (c / d) * (b * d) = ((a / b) * b) * ((c / d) * d) := by grind
        rw [this, rat_div_mul_cancel hb, rat_div_mul_cancel hd]
      have h4 := congrArg (fun z => z * (b * d)⁻¹) hmul
      simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hbd, Rat.mul_one] at h4
      grind
    have hb1 : rpow (M : Rat) C_u * rpow ((L - K_r : Nat) : Rat) C_u ≠ 0 :=
      rat_ne_zero_of_pos (Rat.mul_pos (rpow_pos (rat_pos_of_nat_pos hM) C_u) (rpow_pos (rat_pos_of_nat_pos hLK_pos) C_u))
    have hd1 : rpow (M : Rat) C_r * rpow (K_r : Rat) C_r ≠ 0 :=
      rat_ne_zero_of_pos (Rat.mul_pos (rpow_pos (rat_pos_of_nat_pos hM) C_r) (rpow_pos (rat_pos_of_nat_pos hKr_pos) C_r))
    have hb2 : rpow (M : Rat) C_u * rpow (L_u : Rat) C_u ≠ 0 :=
      rat_ne_zero_of_pos (Rat.mul_pos (rpow_pos (rat_pos_of_nat_pos hM) C_u) (rpow_pos (rat_pos_of_nat_pos hLu) C_u))
    have hd2 : rpow (M : Rat) C_r * rpow (L_r : Rat) C_r ≠ 0 :=
      rat_ne_zero_of_pos (Rat.mul_pos (rpow_pos (rat_pos_of_nat_pos hM) C_r) (rpow_pos (rat_pos_of_nat_pos hLr_pos) C_r))
    rw [hsimp_pair _ _ _ _ hb1 hd1, hsimp_pair _ _ _ _ hb2 hd2]
    have hre1 : (rpow (M : Rat) C_u * rpow ((L - K_r : Nat) : Rat) C_u) *
        (rpow (M : Rat) C_r * rpow (K_r : Rat) C_r) =
        (rpow (M : Rat) C_u * rpow (M : Rat) C_r) * (rpow ((L - K_r : Nat) : Rat) C_u * rpow (K_r : Rat) C_r) := by grind
    have hre2 : (rpow (M : Rat) C_u * rpow (L_u : Rat) C_u) *
        (rpow (M : Rat) C_r * rpow (L_r : Rat) C_r) =
        (rpow (M : Rat) C_u * rpow (M : Rat) C_r) * (rpow (L_u : Rat) C_u * rpow (L_r : Rat) C_r) := by grind
    rw [hre1, hre2]
    exact hdiv_step
  have hstep := Rat.mul_le_mul_of_nonneg_right hkl_mono (finProdInvFreq_nonneg M c)
  grind

/-- Pure-kernel log-free monotonicity of binary KL divergence in `p = C_u / M ≥ a / (a + b) ≥ (L - K_r) / L`:
    proves `((a*L / (D*(L-K_r)))^a * (b*L / (D*K_r))^b)^M ≤ (KL_factor(C_u, C_r))^D` with `D = a + b`. -/
private theorem binary_kl_mono_ge_ref (C_u C_r M L K_r a b : Nat)
    (hC : C_u + C_r = M) (hM : 0 < M)
    (hKr_pos : 0 < K_r) (hKr_lt : K_r < L)
    (ha : 0 < a) (hb : 0 < b)
    (href_bind : (a + b) * (L - K_r) ≤ a * L)
    (hPu : a * M ≤ (a + b) * C_u) :
    rpow (rpow (((a : Rat) * (L : Rat)) / (((a + b : Nat) : Rat) * ((L - K_r : Nat) : Rat))) a *
          rpow (((b : Rat) * (L : Rat)) / (((a + b : Nat) : Rat) * (K_r : Rat))) b) M ≤
    rpow (rpow (((C_u : Rat) * (L : Rat)) / ((M : Rat) * ((L - K_r : Nat) : Rat))) C_u *
          rpow (((C_r : Rat) * (L : Rat)) / ((M : Rat) * (K_r : Rat))) C_r) (a + b) := by
  let D := a + b
  have hD_pos : 0 < D := by omega
  have hLK_pos : 0 < L - K_r := by omega
  have hCu_pos : 0 < C_u := by
    by_cases h0 : C_u = 0
    · rw [h0, Nat.mul_zero] at hPu
      have : 0 < a * M := Nat.mul_pos ha hM
      omega
    · omega
  -- Step 1: 2-term Gibbs inequality: `(a / D)^C_u * (b / D)^C_r ≤ (C_u / M)^C_u * (C_r / M)^C_r`
  have hD_ne : (D : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos hD_pos)
  have hM_ne : (M : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos hM)
  have hCu_ne : (C_u : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos hCu_pos)
  have hgibbs2 :
      rpow ((a : Rat) / (D : Rat)) C_u * rpow ((b : Rat) / (D : Rat)) C_r ≤
      rpow ((C_u : Rat) / (M : Rat)) C_u * rpow ((C_r : Rat) / (M : Rat)) C_r := by
    let x1 : Rat := ((a : Rat) * (M : Rat)) / ((D : Rat) * (C_u : Rat))
    let x2 : Rat := if 0 < C_r then ((b : Rat) * (M : Rat)) / ((D : Rat) * (C_r : Rat)) else 0
    have hx1 : 0 ≤ x1 := rat_div_nonneg
      (Rat.mul_nonneg (rat_nonneg_of_nat a) (rat_nonneg_of_nat M))
      (Rat.mul_nonneg (rat_nonneg_of_nat D) (rat_nonneg_of_nat C_u))
    have hx2 : 0 ≤ x2 := by
      dsimp only [x2]
      split
      · exact rat_div_nonneg
          (Rat.mul_nonneg (rat_nonneg_of_nat b) (rat_nonneg_of_nat M))
          (Rat.mul_nonneg (rat_nonneg_of_nat D) (rat_nonneg_of_nat C_r))
      · grind
    have ham := two_term_am_gm C_u C_r hx1 hx2
    rw [hC] at ham
    have ht1 : (C_u : Rat) * x1 = ((a : Rat) * (M : Rat)) / (D : Rat) := by
      dsimp only [x1]
      have hDCu_ne : (D : Rat) * (C_u : Rat) ≠ 0 :=
        rat_ne_zero_of_pos (Rat.mul_pos (rat_pos_of_nat_pos hD_pos) (rat_pos_of_nat_pos hCu_pos))
      have hmul : ((C_u : Rat) * (((a : Rat) * (M : Rat)) / ((D : Rat) * (C_u : Rat)))) * ((D : Rat) * (C_u : Rat)) =
          (((a : Rat) * (M : Rat)) / (D : Rat)) * ((D : Rat) * (C_u : Rat)) := by
        have hL : (C_u : Rat) * (((a : Rat) * (M : Rat)) / ((D : Rat) * (C_u : Rat))) * ((D : Rat) * (C_u : Rat)) =
            (C_u : Rat) * ((((a : Rat) * (M : Rat)) / ((D : Rat) * (C_u : Rat))) * ((D : Rat) * (C_u : Rat))) := by grind
        have hR : (((a : Rat) * (M : Rat)) / (D : Rat)) * ((D : Rat) * (C_u : Rat)) =
            ((((a : Rat) * (M : Rat)) / (D : Rat)) * (D : Rat)) * (C_u : Rat) := by grind
        rw [hL, hR, rat_div_mul_cancel hDCu_ne, rat_div_mul_cancel hD_ne]; grind
      have h4 := congrArg (fun z => z * ((D : Rat) * (C_u : Rat))⁻¹) hmul
      simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hDCu_ne, Rat.mul_one] at h4
      grind
    have ht2 : (C_r : Rat) * x2 ≤ ((b : Rat) * (M : Rat)) / (D : Rat) := by
      dsimp only [x2]
      by_cases hcr : 0 < C_r
      · simp only [hcr, ↓reduceIte]
        have hDCr_ne : (D : Rat) * (C_r : Rat) ≠ 0 :=
          rat_ne_zero_of_pos (Rat.mul_pos (rat_pos_of_nat_pos hD_pos) (rat_pos_of_nat_pos hcr))
        have heq : (C_r : Rat) * (((b : Rat) * (M : Rat)) / ((D : Rat) * (C_r : Rat))) =
            ((b : Rat) * (M : Rat)) / (D : Rat) := by
          have hmul : ((C_r : Rat) * (((b : Rat) * (M : Rat)) / ((D : Rat) * (C_r : Rat)))) * ((D : Rat) * (C_r : Rat)) =
              (((b : Rat) * (M : Rat)) / (D : Rat)) * ((D : Rat) * (C_r : Rat)) := by
            have hL : (C_r : Rat) * (((b : Rat) * (M : Rat)) / ((D : Rat) * (C_r : Rat))) * ((D : Rat) * (C_r : Rat)) =
                (C_r : Rat) * ((((b : Rat) * (M : Rat)) / ((D : Rat) * (C_r : Rat))) * ((D : Rat) * (C_r : Rat))) := by grind
            have hR : (((b : Rat) * (M : Rat)) / (D : Rat)) * ((D : Rat) * (C_r : Rat)) =
                ((((b : Rat) * (M : Rat)) / (D : Rat)) * (D : Rat)) * (C_r : Rat) := by grind
            rw [hL, hR, rat_div_mul_cancel hDCr_ne, rat_div_mul_cancel hD_ne]; grind
          have h4 := congrArg (fun z => z * ((D : Rat) * (C_r : Rat))⁻¹) hmul
          simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hDCr_ne, Rat.mul_one] at h4
          grind
        grind
      · simp only [hcr, ↓reduceIte]
        have : 0 ≤ ((b : Rat) * (M : Rat)) / (D : Rat) :=
          rat_div_nonneg (Rat.mul_nonneg (rat_nonneg_of_nat b) (rat_nonneg_of_nat M)) (rat_nonneg_of_nat D)
        grind
    have hsum_le : (C_u : Rat) * x1 + (C_r : Rat) * x2 ≤ (M : Rat) := by
      have habD : ((a : Rat) * (M : Rat)) / (D : Rat) + ((b : Rat) * (M : Rat)) / (D : Rat) = (M : Rat) := by
        rw [Rat.div_def, Rat.div_def]
        have hD_eq : (a : Rat) + (b : Rat) = (D : Rat) := by dsimp only [D]; grind
        have : (a : Rat) * (M : Rat) * (D : Rat)⁻¹ + (b : Rat) * (M : Rat) * (D : Rat)⁻¹ =
            ((a : Rat) + (b : Rat)) * (D : Rat)⁻¹ * (M : Rat) := by grind
        rw [this, hD_eq, Rat.mul_inv_cancel _ hD_ne, Rat.one_mul]
      grind
    have hS_nn : 0 ≤ (C_u : Rat) * x1 + (C_r : Rat) * x2 := by
      have h1 := Rat.mul_nonneg (rat_nonneg_of_nat C_u) hx1
      have h2 := Rat.mul_nonneg (rat_nonneg_of_nat C_r) hx2
      grind
    have hpow_le := rpow_le_rpow hS_nn hsum_le M
    have hprod_le1 : rpow x1 C_u * rpow x2 C_r ≤ 1 :=
      rat_le_of_mul_le_mul_left (rpow_pos (rat_pos_of_nat_pos hM) M) (by grind)
    have hmul_rhs := Rat.mul_le_mul_of_nonneg_right hprod_le1
      (Rat.mul_nonneg
        (rpow_nonneg (rat_div_nonneg (rat_nonneg_of_nat C_u) (rat_nonneg_of_nat M)) C_u)
        (rpow_nonneg (rat_div_nonneg (rat_nonneg_of_nat C_r) (rat_nonneg_of_nat M)) C_r))
    have hc1 : rpow x1 C_u * rpow ((C_u : Rat) / (M : Rat)) C_u = rpow ((a : Rat) / (D : Rat)) C_u := by
      rw [← rpow_mul_base]
      have hbase : x1 * ((C_u : Rat) / (M : Rat)) = (a : Rat) / (D : Rat) := by
        dsimp only [x1]
        have hDMCu_ne : ((D : Rat) * (C_u : Rat)) * (M : Rat) ≠ 0 :=
          rat_ne_zero_of_pos (Rat.mul_pos (Rat.mul_pos (rat_pos_of_nat_pos hD_pos) (rat_pos_of_nat_pos hCu_pos))
            (rat_pos_of_nat_pos hM))
        have hDCu_ne : (D : Rat) * (C_u : Rat) ≠ 0 :=
          rat_ne_zero_of_pos (Rat.mul_pos (rat_pos_of_nat_pos hD_pos) (rat_pos_of_nat_pos hCu_pos))
        have hmul : (((a : Rat) * (M : Rat)) / ((D : Rat) * (C_u : Rat)) * ((C_u : Rat) / (M : Rat))) *
            (((D : Rat) * (C_u : Rat)) * (M : Rat)) =
            ((a : Rat) / (D : Rat)) * (((D : Rat) * (C_u : Rat)) * (M : Rat)) := by
          have hL : (((a : Rat) * (M : Rat)) / ((D : Rat) * (C_u : Rat)) * ((C_u : Rat) / (M : Rat))) *
              (((D : Rat) * (C_u : Rat)) * (M : Rat)) =
              ((((a : Rat) * (M : Rat)) / ((D : Rat) * (C_u : Rat))) * ((D : Rat) * (C_u : Rat))) *
              (((C_u : Rat) / (M : Rat)) * (M : Rat)) := by grind
          have hR : ((a : Rat) / (D : Rat)) * (((D : Rat) * (C_u : Rat)) * (M : Rat)) =
              (((a : Rat) / (D : Rat)) * (D : Rat)) * ((C_u : Rat) * (M : Rat)) := by grind
          rw [hL, hR, rat_div_mul_cancel hDCu_ne, rat_div_mul_cancel hM_ne, rat_div_mul_cancel hD_ne]; grind
        have h4 := congrArg (fun z => z * (((D : Rat) * (C_u : Rat)) * (M : Rat))⁻¹) hmul
        rw [Rat.mul_assoc, Rat.mul_inv_cancel _ hDMCu_ne, Rat.mul_one,
            Rat.mul_assoc, Rat.mul_inv_cancel _ hDMCu_ne, Rat.mul_one] at h4
        exact h4
      rw [hbase]
    have hc2 : rpow x2 C_r * rpow ((C_r : Rat) / (M : Rat)) C_r = rpow ((b : Rat) / (D : Rat)) C_r := by
      by_cases hcr : 0 < C_r
      · rw [← rpow_mul_base]
        have hbase : x2 * ((C_r : Rat) / (M : Rat)) = (b : Rat) / (D : Rat) := by
          dsimp only [x2]; simp only [hcr, ↓reduceIte]
          have hDCr_ne : (D : Rat) * (C_r : Rat) ≠ 0 :=
            rat_ne_zero_of_pos (Rat.mul_pos (rat_pos_of_nat_pos hD_pos) (rat_pos_of_nat_pos hcr))
          have hDMCr_ne : ((D : Rat) * (C_r : Rat)) * (M : Rat) ≠ 0 :=
            rat_ne_zero_of_pos (Rat.mul_pos (Rat.mul_pos (rat_pos_of_nat_pos hD_pos) (rat_pos_of_nat_pos hcr))
              (rat_pos_of_nat_pos hM))
          have hmul : (((b : Rat) * (M : Rat)) / ((D : Rat) * (C_r : Rat)) * ((C_r : Rat) / (M : Rat))) *
              (((D : Rat) * (C_r : Rat)) * (M : Rat)) =
              ((b : Rat) / (D : Rat)) * (((D : Rat) * (C_r : Rat)) * (M : Rat)) := by
            have hL : (((b : Rat) * (M : Rat)) / ((D : Rat) * (C_r : Rat)) * ((C_r : Rat) / (M : Rat))) *
                (((D : Rat) * (C_r : Rat)) * (M : Rat)) =
                ((((b : Rat) * (M : Rat)) / ((D : Rat) * (C_r : Rat))) * ((D : Rat) * (C_r : Rat))) *
                (((C_r : Rat) / (M : Rat)) * (M : Rat)) := by grind
            have hR : ((b : Rat) / (D : Rat)) * (((D : Rat) * (C_r : Rat)) * (M : Rat)) =
                (((b : Rat) / (D : Rat)) * (D : Rat)) * ((C_r : Rat) * (M : Rat)) := by grind
            rw [hL, hR, rat_div_mul_cancel hDCr_ne, rat_div_mul_cancel hM_ne, rat_div_mul_cancel hD_ne]; grind
          have h4 := congrArg (fun z => z * (((D : Rat) * (C_r : Rat)) * (M : Rat))⁻¹) hmul
          rw [Rat.mul_assoc, Rat.mul_inv_cancel _ hDMCr_ne, Rat.mul_one,
              Rat.mul_assoc, Rat.mul_inv_cancel _ hDMCr_ne, Rat.mul_one] at h4
          exact h4
        rw [hbase]
      · have hcr0 : C_r = 0 := by omega
        rw [hcr0]; simp only [rpow_zero]; grind
    have hrearr :
        rpow x1 C_u * rpow x2 C_r * (rpow ((C_u : Rat) / (M : Rat)) C_u * rpow ((C_r : Rat) / (M : Rat)) C_r) =
        (rpow x1 C_u * rpow ((C_u : Rat) / (M : Rat)) C_u) *
        (rpow x2 C_r * rpow ((C_r : Rat) / (M : Rat)) C_r) := by grind
    rw [hrearr, hc1, hc2, Rat.one_mul] at hmul_rhs
    exact hmul_rhs
  -- Multiply both sides by `(L / (L - K_r))^C_u * (L / K_r)^C_r ≥ 0`
  let A : Rat := ((a : Rat) * (L : Rat)) / ((D : Rat) * ((L - K_r : Nat) : Rat))
  let B : Rat := ((b : Rat) * (L : Rat)) / ((D : Rat) * (K_r : Rat))
  have hLK_ne : ((L - K_r : Nat) : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos hLK_pos)
  have hKr_ne : (K_r : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos hKr_pos)
  have hdiv_prod : ∀ (u v w z : Rat), v ≠ 0 → z ≠ 0 → (u / v) * (w / z) = (u * w) / (v * z) := by
    intro u v w z hv hz
    have hvz : v * z ≠ 0 := by
      intro h0
      have := congrArg (fun t => v⁻¹ * t) h0
      rw [← Rat.mul_assoc, Rat.inv_mul_cancel v hv, Rat.one_mul, Rat.mul_zero] at this
      exact hz this
    have hmul : ((u / v) * (w / z)) * (v * z) = ((u * w) / (v * z)) * (v * z) := by
      rw [rat_div_mul_cancel hvz]
      have : (u / v) * (w / z) * (v * z) = ((u / v) * v) * ((w / z) * z) := by grind
      rw [this, rat_div_mul_cancel hv, rat_div_mul_cancel hz]
    have h4 := congrArg (fun t => t * (v * z)⁻¹) hmul
    simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hvz, Rat.mul_one] at h4
    grind
  have hstep1 :
      rpow A C_u * rpow B C_r ≤
      rpow (((C_u : Rat) * (L : Rat)) / ((M : Rat) * ((L - K_r : Nat) : Rat))) C_u *
      rpow (((C_r : Rat) * (L : Rat)) / ((M : Rat) * (K_r : Rat))) C_r := by
    have hscale_nn : 0 ≤ rpow ((L : Rat) / ((L - K_r : Nat) : Rat)) C_u * rpow ((L : Rat) / (K_r : Rat)) C_r :=
      Rat.mul_nonneg
        (rpow_nonneg (rat_div_nonneg (rat_nonneg_of_nat L) (rat_nonneg_of_nat (L - K_r))) C_u)
        (rpow_nonneg (rat_div_nonneg (rat_nonneg_of_nat L) (rat_nonneg_of_nat K_r)) C_r)
    have hm := Rat.mul_le_mul_of_nonneg_right hgibbs2 hscale_nn
    have hL_eq :
        rpow ((a : Rat) / (D : Rat)) C_u * rpow ((b : Rat) / (D : Rat)) C_r *
        (rpow ((L : Rat) / ((L - K_r : Nat) : Rat)) C_u * rpow ((L : Rat) / (K_r : Rat)) C_r) =
        rpow A C_u * rpow B C_r := by
      have : rpow ((a : Rat) / (D : Rat)) C_u * rpow ((b : Rat) / (D : Rat)) C_r *
          (rpow ((L : Rat) / ((L - K_r : Nat) : Rat)) C_u * rpow ((L : Rat) / (K_r : Rat)) C_r) =
          (rpow ((a : Rat) / (D : Rat)) C_u * rpow ((L : Rat) / ((L - K_r : Nat) : Rat)) C_u) *
          (rpow ((b : Rat) / (D : Rat)) C_r * rpow ((L : Rat) / (K_r : Rat)) C_r) := by grind
      rw [this, ← rpow_mul_base, ← rpow_mul_base, hdiv_prod _ _ _ _ hD_ne hLK_ne, hdiv_prod _ _ _ _ hD_ne hKr_ne]
    have hR_eq :
        rpow ((C_u : Rat) / (M : Rat)) C_u * rpow ((C_r : Rat) / (M : Rat)) C_r *
        (rpow ((L : Rat) / ((L - K_r : Nat) : Rat)) C_u * rpow ((L : Rat) / (K_r : Rat)) C_r) =
        rpow (((C_u : Rat) * (L : Rat)) / ((M : Rat) * ((L - K_r : Nat) : Rat))) C_u *
        rpow (((C_r : Rat) * (L : Rat)) / ((M : Rat) * (K_r : Rat))) C_r := by
      have : rpow ((C_u : Rat) / (M : Rat)) C_u * rpow ((C_r : Rat) / (M : Rat)) C_r *
          (rpow ((L : Rat) / ((L - K_r : Nat) : Rat)) C_u * rpow ((L : Rat) / (K_r : Rat)) C_r) =
          (rpow ((C_u : Rat) / (M : Rat)) C_u * rpow ((L : Rat) / ((L - K_r : Nat) : Rat)) C_u) *
          (rpow ((C_r : Rat) / (M : Rat)) C_r * rpow ((L : Rat) / (K_r : Rat)) C_r) := by grind
      rw [this, ← rpow_mul_base, ← rpow_mul_base, hdiv_prod _ _ _ _ hM_ne hLK_ne, hdiv_prod _ _ _ _ hM_ne hKr_ne]
    rw [hL_eq, hR_eq] at hm
    exact hm
  -- Step 2: `B ≤ A`, so `(A^a * B^b)^M ≤ (A^C_u * B^C_r)^D` since `D * C_u ≥ a * M`!
  have hA_nn : 0 ≤ A := rat_div_nonneg
    (Rat.mul_nonneg (rat_nonneg_of_nat a) (rat_nonneg_of_nat L))
    (Rat.mul_nonneg (rat_nonneg_of_nat D) (rat_nonneg_of_nat (L - K_r)))
  have hB_nn : 0 ≤ B := rat_div_nonneg
    (Rat.mul_nonneg (rat_nonneg_of_nat b) (rat_nonneg_of_nat L))
    (Rat.mul_nonneg (rat_nonneg_of_nat D) (rat_nonneg_of_nat K_r))
  have hBleA : B ≤ A := by
    have hden_pos : 0 < (D : Rat) * ((L - K_r : Nat) : Rat) * (K_r : Rat) :=
      Rat.mul_pos (Rat.mul_pos (rat_pos_of_nat_pos hD_pos) (rat_pos_of_nat_pos hLK_pos))
        (rat_pos_of_nat_pos hKr_pos)
    apply rat_le_of_mul_le_mul_right hden_pos
    have hDLK_ne : (D : Rat) * ((L - K_r : Nat) : Rat) ≠ 0 :=
      rat_ne_zero_of_pos (Rat.mul_pos (rat_pos_of_nat_pos hD_pos) (rat_pos_of_nat_pos hLK_pos))
    have hDKr_ne : (D : Rat) * (K_r : Rat) ≠ 0 :=
      rat_ne_zero_of_pos (Rat.mul_pos (rat_pos_of_nat_pos hD_pos) (rat_pos_of_nat_pos hKr_pos))
    have hBL : B * ((D : Rat) * ((L - K_r : Nat) : Rat) * (K_r : Rat)) =
        (b : Rat) * (L : Rat) * ((L - K_r : Nat) : Rat) := by
      dsimp only [B]
      have : (((b : Rat) * (L : Rat)) / ((D : Rat) * (K_r : Rat))) *
          ((D : Rat) * ((L - K_r : Nat) : Rat) * (K_r : Rat)) =
          ((((b : Rat) * (L : Rat)) / ((D : Rat) * (K_r : Rat))) * ((D : Rat) * (K_r : Rat))) *
          ((L - K_r : Nat) : Rat) := by grind
      rw [this, rat_div_mul_cancel hDKr_ne]
    have hAL : A * ((D : Rat) * ((L - K_r : Nat) : Rat) * (K_r : Rat)) =
        (a : Rat) * (L : Rat) * (K_r : Rat) := by
      dsimp only [A]
      have : (((a : Rat) * (L : Rat)) / ((D : Rat) * ((L - K_r : Nat) : Rat))) *
          ((D : Rat) * ((L - K_r : Nat) : Rat) * (K_r : Rat)) =
          ((((a : Rat) * (L : Rat)) / ((D : Rat) * ((L - K_r : Nat) : Rat))) * ((D : Rat) * ((L - K_r : Nat) : Rat))) *
          (K_r : Rat) := by grind
      rw [this, rat_div_mul_cancel hDLK_ne]
    rw [hBL, hAL]
    have hnat : b * (L - K_r) ≤ a * K_r := by
      have hLsplit : L = (L - K_r) + K_r := by omega
      have h1 : a * L = a * (L - K_r) + a * K_r := by
        conv => lhs; rw [hLsplit]
        exact Nat.mul_add a (L - K_r) K_r
      have h2 : (a + b) * (L - K_r) = a * (L - K_r) + b * (L - K_r) := Nat.add_mul a b (L - K_r)
      omega
    have hnatR : (b : Rat) * ((L - K_r : Nat) : Rat) ≤ (a : Rat) * (K_r : Rat) := by
      have := Rat.natCast_le_natCast.mpr hnat
      grind
    have hmulL := Rat.mul_le_mul_of_nonneg_right hnatR (rat_nonneg_of_nat L)
    grind
  let gap : Nat := D * C_u - a * M
  have hPu' : a * M ≤ D * C_u := hPu
  have hCu_split : C_u * D = a * M + gap := by
    have : D * C_u = C_u * D := Nat.mul_comm D C_u
    dsimp only [gap]
    omega
  have hCr_split : b * M = gap + C_r * D := by
    have hDM : D * M = D * C_u + D * C_r := by rw [← hC, Nat.mul_add]
    have habM : D * M = a * M + b * M := Nat.add_mul a b M
    have hcomm1 : C_r * D = D * C_r := Nat.mul_comm C_r D
    dsimp only [gap]
    omega
  have hstep2 : rpow (rpow A a * rpow B b) M ≤ rpow (rpow A C_u * rpow B C_r) D := by
    rw [rpow_mul_base, rpow_mul_base, rpow_mul_exp, rpow_mul_exp, rpow_mul_exp, rpow_mul_exp]
    rw [hCu_split, hCr_split, rpow_add, rpow_add]
    have hgap_le : rpow B gap ≤ rpow A gap := rpow_le_rpow hB_nn hBleA gap
    have hscale1 := Rat.mul_le_mul_of_nonneg_left hgap_le (rpow_nonneg hA_nn (a * M))
    have hscale2 := Rat.mul_le_mul_of_nonneg_right hscale1 (rpow_nonneg hB_nn (C_r * D))
    grind
  have hstep1_D := rpow_le_rpow (Rat.mul_nonneg (rpow_nonneg hA_nn C_u) (rpow_nonneg hB_nn C_r)) hstep1 D
  grind

/-- Composed operating-point theorem (`L = 512, K_rare = 150, P_u ≥ 24/25 = 96%`):
    directly composes `pair_tans_floor_waste` to prove strictly `> +0.15 bpw` TRUE total rate
    waste above full Shannon entropy `H(c)` (`(R_tANS - H(c)) / 2 > 15/100 bpw`, in exact
    log-free form `2^(15 * M) * (2^(M * H(c)))^50 < (2^(M * R_tANS))^50`). -/
theorem pair_tans_L512_K150_waste_gt_0p15 {K : Nat} (M : Nat) (isRare : Fin K → Bool)
    (c F : Fin K → Nat)
    (hsumc : finSum c = M)
    (hM : 0 < M)
    (hsumF : finSum F = 512)
    (hfloor : ∀ i : Fin K, isRare i = true → 1 ≤ F i)
    (hKr : finCountWhere isRare = 150)
    (hLu : 0 < finSumWhere (fun i => !isRare i) F)
    (hFpos : ∀ i : Fin K, 0 < c i → 0 < F i)
    (hPu : 24 * M ≤ 25 * finSumWhere (fun i => !isRare i) c) :
    rpow (rpow 2 15) M * rpow (finProdInvFreq M c) 50 <
    rpow (finProdCodeLen 512 (fun _ => true) c F) 50 := by
  have hBind : M * (512 - finCountWhere isRare) ≤ finSumWhere (fun i => !isRare i) c * 512 := by
    rw [hKr]; omega
  have hfw := pair_tans_floor_waste M 512 isRare c F hsumc hM hsumF hfloor
    (by rw [hKr]; omega) hLu hFpos hBind
  have hC : finSumWhere (fun i => !isRare i) c + finSumWhere isRare c = M := by
    have hpart := finSumWhere_partition isRare c
    omega
  have hmono := binary_kl_mono_ge_ref
    (finSumWhere (fun i => !isRare i) c) (finSumWhere isRare c) M 512 (finCountWhere isRare) 24 1
    hC hM (by rw [hKr]; omega) (by rw [hKr]; omega) (by omega) (by omega)
    (by rw [hKr]; omega) hPu
  -- Square `hmono` (power 2 on both sides -> exponent 50 = 25 * 2 on KL factor)
  let A : Rat := (((24 : Nat) : Rat) * ((512 : Nat) : Rat)) / (((25 : Nat) : Rat) * ((362 : Nat) : Rat))
  let B : Rat := (((1 : Nat) : Rat) * ((512 : Nat) : Rat)) / (((25 : Nat) : Rat) * ((150 : Nat) : Rat))
  have hmono_rw :
      rpow (rpow A 24 * rpow B 1) M ≤
      rpow (rpow (((finSumWhere (fun i => !isRare i) c : Rat) * (512 : Rat)) /
                  ((M : Rat) * ((512 - finCountWhere isRare : Nat) : Rat)))
                 (finSumWhere (fun i => !isRare i) c) *
            rpow (((finSumWhere isRare c : Rat) * (512 : Rat)) /
                  ((M : Rat) * (finCountWhere isRare : Rat)))
                 (finSumWhere isRare c)) 25 := by
    have hKr1 : 512 - finCountWhere isRare = 362 := by omega
    have hKr2 : finCountWhere isRare = 150 := hKr
    dsimp only [A, B]
    have hmono' := hmono
    rw [hKr1, hKr2] at hmono'
    rw [hKr1, hKr2]
    exact hmono'
  have hAB_nn : 0 ≤ rpow A 24 * rpow B 1 :=
    Rat.mul_nonneg (rpow_nonneg (by dsimp only [A]; grind) 24) (rpow_nonneg (by dsimp only [B]; grind) 1)
  have hmono2 := rpow_le_rpow (rpow_nonneg hAB_nn M) hmono_rw 2
  rw [rpow_mul_exp, rpow_mul_exp] at hmono2
  have hswap : rpow (rpow A 24 * rpow B 1) (M * 2) = rpow (rpow (rpow A 24 * rpow B 1) 2) M := by
    rw [rpow_mul_exp, Nat.mul_comm]
  rw [hswap] at hmono2
  -- Exact pure-kernel big-int check: `2^15 < (A^24 * B^1)^2`
  have hnum_nat : 2 ^ 15 * (((25 * 362) ^ 24 * (25 * 150)) ^ 2) < ((24 * 512) ^ 24 * 512) ^ 2 := by
    decide
  have hbase_lt : rpow 2 15 < rpow (rpow A 24 * rpow B 1) 2 := by
    have hA_eq : rpow A 24 = ((24 * 512 : Nat) : Rat) ^ 0 * rpow ((24 * 512 : Nat) : Rat) 24 /
        rpow ((25 * 362 : Nat) : Rat) 24 := by
      dsimp only [A]
      rw [rpow_div _ _ (by grind) 24]; grind
    have hden_pos : (0 : Rat) < rpow (((25 * 362) ^ 24 * (25 * 150) : Nat) : Rat) 2 :=
      rpow_pos (rat_pos_of_nat_pos (by decide)) 2
    have hAB_eq : rpow (rpow A 24 * rpow B 1) 2 =
        ((((24 * 512) ^ 24 * 512) ^ 2 : Nat) : Rat) /
        (((((25 * 362) ^ 24 * (25 * 150)) ^ 2) : Nat) : Rat) := by
      dsimp only [A, B]
      rw [rpow_div _ _ (by grind) 24, rpow_div _ _ (by grind) 1]
      have hnum1 : rpow ((24 : Rat) * 512) 24 = (((24 * 512) ^ 24 : Nat) : Rat) := by
        have : (24 : Rat) * 512 = ((24 * 512 : Nat) : Rat) := by grind
        rw [this, rpow_natCast]
      have hden1 : rpow ((25 : Rat) * 362) 24 = (((25 * 362) ^ 24 : Nat) : Rat) := by
        have : (25 : Rat) * 362 = ((25 * 362 : Nat) : Rat) := by grind
        rw [this, rpow_natCast]
      have hnum2 : rpow ((1 : Rat) * 512) 1 = ((512 : Nat) : Rat) := by
        simp only [rpow_succ, rpow_zero]; grind
      have hden2 : rpow ((25 : Rat) * 150) 1 = ((25 * 150 : Nat) : Rat) := by
        simp only [rpow_succ, rpow_zero]; grind
      have h24_eq : ((24 : Nat) : Rat) * ((512 : Nat) : Rat) = (24 : Rat) * 512 := by grind
      have h25_eq : ((25 : Nat) : Rat) * ((362 : Nat) : Rat) = (25 : Rat) * 362 := by grind
      have h1_eq : ((1 : Nat) : Rat) * ((512 : Nat) : Rat) = (1 : Rat) * 512 := by grind
      have h150_eq : ((25 : Nat) : Rat) * ((150 : Nat) : Rat) = (25 : Rat) * 150 := by grind
      rw [h24_eq, h25_eq, h1_eq, h150_eq, hnum1, hden1, hnum2, hden2]
      have hprod_div :
          ((((24 * 512) ^ 24 : Nat) : Rat) / (((25 * 362) ^ 24 : Nat) : Rat)) *
          (((512 : Nat) : Rat) / ((25 * 150 : Nat) : Rat)) =
          ((((24 * 512) ^ 24 * 512 : Nat) : Rat)) / ((((25 * 362) ^ 24 * (25 * 150) : Nat) : Rat)) := by
        have hb1 : (((25 * 362) ^ 24 : Nat) : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos (by decide))
        have hb2 : ((25 * 150 : Nat) : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos (by decide))
        have hbb : ((((25 * 362) ^ 24 * (25 * 150) : Nat) : Rat)) ≠ 0 :=
          rat_ne_zero_of_pos (rat_pos_of_nat_pos (by decide))
        have hmul :
            (((((24 * 512) ^ 24 : Nat) : Rat) / (((25 * 362) ^ 24 : Nat) : Rat)) *
             (((512 : Nat) : Rat) / ((25 * 150 : Nat) : Rat))) *
            ((((25 * 362) ^ 24 * (25 * 150) : Nat) : Rat)) =
            (((((24 * 512) ^ 24 * 512 : Nat) : Rat)) / ((((25 * 362) ^ 24 * (25 * 150) : Nat) : Rat))) *
            ((((25 * 362) ^ 24 * (25 * 150) : Nat) : Rat)) := by
          rw [rat_div_mul_cancel hbb]
          have hcastD : ((((25 * 362) ^ 24 * (25 * 150) : Nat) : Rat)) =
              (((25 * 362) ^ 24 : Nat) : Rat) * ((25 * 150 : Nat) : Rat) := by grind
          have hcastN : ((((24 * 512) ^ 24 * 512 : Nat) : Rat)) =
              (((24 * 512) ^ 24 : Nat) : Rat) * ((512 : Nat) : Rat) := by grind
          rw [hcastD, hcastN]
          have hL :
              ((((24 * 512) ^ 24 : Nat) : Rat) / (((25 * 362) ^ 24 : Nat) : Rat)) *
              (((512 : Nat) : Rat) / ((25 * 150 : Nat) : Rat)) *
              ((((25 * 362) ^ 24 : Nat) : Rat) * ((25 * 150 : Nat) : Rat)) =
              (((((24 * 512) ^ 24 : Nat) : Rat) / (((25 * 362) ^ 24 : Nat) : Rat)) *
                (((25 * 362) ^ 24 : Nat) : Rat)) *
              ((((512 : Nat) : Rat) / ((25 * 150 : Nat) : Rat)) * ((25 * 150 : Nat) : Rat)) := by grind
          rw [hL, rat_div_mul_cancel hb1, rat_div_mul_cancel hb2]
        have h4 := congrArg (fun z => z * ((((25 * 362) ^ 24 * (25 * 150) : Nat) : Rat))⁻¹) hmul
        simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hbb, Rat.mul_one] at h4
        grind
      rw [hprod_div, rpow_div _ _ (rat_ne_zero_of_pos (rat_pos_of_nat_pos (by decide))) 2,
          rpow_natCast, rpow_natCast]
    rw [hAB_eq]
    have h215 : rpow (2 : Rat) 15 = ((2 ^ 15 : Nat) : Rat) := rpow_natCast 2 15
    rw [h215]
    have hD_pos : (0 : Rat) < (((((25 * 362) ^ 24 * (25 * 150)) ^ 2) : Nat) : Rat) :=
      rat_pos_of_nat_pos (by decide)
    have hD_ne : (((((25 * 362) ^ 24 * (25 * 150)) ^ 2) : Nat) : Rat) ≠ 0 := rat_ne_zero_of_pos hD_pos
    have hnum_R : ((2 ^ 15 : Nat) : Rat) * (((((25 * 362) ^ 24 * (25 * 150)) ^ 2) : Nat) : Rat) <
        ((((24 * 512) ^ 24 * 512) ^ 2 : Nat) : Rat) := by
      have := Rat.natCast_lt_natCast.mpr hnum_nat
      grind
    have hdiff := Rat.mul_pos (by grind : 0 < ((((24 * 512) ^ 24 * 512) ^ 2 : Nat) : Rat) -
        ((2 ^ 15 : Nat) : Rat) * (((((25 * 362) ^ 24 * (25 * 150)) ^ 2) : Nat) : Rat))
        (rat_inv_pos hD_pos)
    have hid :
        (((((24 * 512) ^ 24 * 512) ^ 2 : Nat) : Rat) -
         ((2 ^ 15 : Nat) : Rat) * (((((25 * 362) ^ 24 * (25 * 150)) ^ 2) : Nat) : Rat)) *
        (((((25 * 362) ^ 24 * (25 * 150)) ^ 2) : Nat) : Rat)⁻¹ =
        ((((24 * 512) ^ 24 * 512) ^ 2 : Nat) : Rat) / (((((25 * 362) ^ 24 * (25 * 150)) ^ 2) : Nat) : Rat) -
        ((2 ^ 15 : Nat) : Rat) := by
      rw [Rat.div_def]
      have : (((((24 * 512) ^ 24 * 512) ^ 2 : Nat) : Rat) -
          ((2 ^ 15 : Nat) : Rat) * (((((25 * 362) ^ 24 * (25 * 150)) ^ 2) : Nat) : Rat)) *
          (((((25 * 362) ^ 24 * (25 * 150)) ^ 2) : Nat) : Rat)⁻¹ =
          ((((24 * 512) ^ 24 * 512) ^ 2 : Nat) : Rat) * (((((25 * 362) ^ 24 * (25 * 150)) ^ 2) : Nat) : Rat)⁻¹ -
          ((2 ^ 15 : Nat) : Rat) * ((((((25 * 362) ^ 24 * (25 * 150)) ^ 2) : Nat) : Rat) *
            (((((25 * 362) ^ 24 * (25 * 150)) ^ 2) : Nat) : Rat)⁻¹) := by grind
      rw [this, Rat.mul_inv_cancel _ hD_ne, Rat.mul_one]
    grind
  -- Chain strict monotonicity `rpow (rpow 2 15) M < rpow (rpow (rpow A 24 * rpow B 1) 2) M ≤ KL^50`
  have hstrict_M : rpow (rpow 2 15) M < rpow (rpow (rpow A 24 * rpow B 1) 2) M :=
    rpow_lt_rpow (rpow_nonneg (by grind : (0 : Rat) ≤ 2) 15) hbase_lt hM
  have hfw50 := rpow_le_rpow
    (Rat.mul_nonneg
      (Rat.mul_nonneg
        (rpow_nonneg (rat_div_nonneg (Rat.mul_nonneg (rat_nonneg_of_nat _) (rat_nonneg_of_nat 512))
          (Rat.mul_nonneg (rat_nonneg_of_nat M) (rat_nonneg_of_nat _))) _)
        (rpow_nonneg (rat_div_nonneg (Rat.mul_nonneg (rat_nonneg_of_nat _) (rat_nonneg_of_nat 512))
          (Rat.mul_nonneg (rat_nonneg_of_nat M) (rat_nonneg_of_nat _))) _))
      (finProdInvFreq_nonneg M c))
    hfw 50
  rw [rpow_mul_base] at hfw50
  have hent_pos : 0 < rpow (finProdInvFreq M c) 50 := rpow_pos (finProdInvFreq_pos M hM c) 50
  have hkl50 : rpow (rpow 2 15) M <
      rpow (rpow (((finSumWhere (fun i => !isRare i) c : Rat) * (512 : Rat)) /
                  ((M : Rat) * ((512 - finCountWhere isRare : Nat) : Rat)))
                 (finSumWhere (fun i => !isRare i) c) *
            rpow (((finSumWhere isRare c : Rat) * (512 : Rat)) /
                  ((M : Rat) * (finCountWhere isRare : Rat)))
                 (finSumWhere isRare c)) 50 := by
    have : 25 * 2 = 50 := rfl
    rw [this] at hmono2
    grind
  have hmul_strict := Rat.mul_pos (by grind : 0 <
      rpow (rpow (((finSumWhere (fun i => !isRare i) c : Rat) * (512 : Rat)) /
                  ((M : Rat) * ((512 - finCountWhere isRare : Nat) : Rat)))
                 (finSumWhere (fun i => !isRare i) c) *
            rpow (((finSumWhere isRare c : Rat) * (512 : Rat)) /
                  ((M : Rat) * (finCountWhere isRare : Rat)))
                 (finSumWhere isRare c)) 50 - rpow (rpow 2 15) M) hent_pos
  grind

/-- Composed operating-point theorem (`L = 512, K_rare = 130, P_u ≥ 29/30 ≈ 96.67%`, satisfied by
    real Qwen3.5-4B `K_rare = 130, P_u = 96.704%`): directly composes `pair_tans_floor_waste`
    to prove strictly `> +0.13 bpw` TRUE total rate waste above `H(c)` from binary-partition
    state theft alone (`(R_tANS - H(c)) / 2 > 39/300 = 13/100 bpw`). -/
theorem pair_tans_L512_K130_qwen35_waste_gt_0p13 {K : Nat} (M : Nat) (isRare : Fin K → Bool)
    (c F : Fin K → Nat)
    (hsumc : finSum c = M)
    (hM : 0 < M)
    (hsumF : finSum F = 512)
    (hfloor : ∀ i : Fin K, isRare i = true → 1 ≤ F i)
    (hKr : finCountWhere isRare = 130)
    (hLu : 0 < finSumWhere (fun i => !isRare i) F)
    (hFpos : ∀ i : Fin K, 0 < c i → 0 < F i)
    (hPu : 29 * M ≤ 30 * finSumWhere (fun i => !isRare i) c) :
    rpow (rpow 2 39) M * rpow (finProdInvFreq M c) 150 <
    rpow (finProdCodeLen 512 (fun _ => true) c F) 150 := by
  have hBind : M * (512 - finCountWhere isRare) ≤ finSumWhere (fun i => !isRare i) c * 512 := by
    rw [hKr]; omega
  have hfw := pair_tans_floor_waste M 512 isRare c F hsumc hM hsumF hfloor
    (by rw [hKr]; omega) hLu hFpos hBind
  have hC : finSumWhere (fun i => !isRare i) c + finSumWhere isRare c = M := by
    have hpart := finSumWhere_partition isRare c
    omega
  have hmono := binary_kl_mono_ge_ref
    (finSumWhere (fun i => !isRare i) c) (finSumWhere isRare c) M 512 (finCountWhere isRare) 29 1
    hC hM (by rw [hKr]; omega) (by rw [hKr]; omega) (by omega) (by omega)
    (by rw [hKr]; omega) hPu
  let A : Rat := (((29 : Nat) : Rat) * ((512 : Nat) : Rat)) / (((30 : Nat) : Rat) * ((382 : Nat) : Rat))
  let B : Rat := (((1 : Nat) : Rat) * ((512 : Nat) : Rat)) / (((30 : Nat) : Rat) * ((130 : Nat) : Rat))
  have hmono_rw :
      rpow (rpow A 29 * rpow B 1) M ≤
      rpow (rpow (((finSumWhere (fun i => !isRare i) c : Rat) * (512 : Rat)) /
                  ((M : Rat) * ((512 - finCountWhere isRare : Nat) : Rat)))
                 (finSumWhere (fun i => !isRare i) c) *
            rpow (((finSumWhere isRare c : Rat) * (512 : Rat)) /
                  ((M : Rat) * (finCountWhere isRare : Rat)))
                 (finSumWhere isRare c)) 30 := by
    have hKr1 : 512 - finCountWhere isRare = 382 := by omega
    have hKr2 : finCountWhere isRare = 130 := hKr
    dsimp only [A, B]
    have hmono' := hmono
    rw [hKr1, hKr2] at hmono'
    rw [hKr1, hKr2]
    exact hmono'
  have hAB_nn : 0 ≤ rpow A 29 * rpow B 1 :=
    Rat.mul_nonneg (rpow_nonneg (by dsimp only [A]; grind) 29) (rpow_nonneg (by dsimp only [B]; grind) 1)
  have hmono5 := rpow_le_rpow (rpow_nonneg hAB_nn M) hmono_rw 5
  rw [rpow_mul_exp, rpow_mul_exp] at hmono5
  have hswap : rpow (rpow A 29 * rpow B 1) (M * 5) = rpow (rpow (rpow A 29 * rpow B 1) 5) M := by
    rw [rpow_mul_exp, Nat.mul_comm]
  rw [hswap] at hmono5
  have hnum_nat : 2 ^ 39 * (((30 * 382) ^ 29 * (30 * 130)) ^ 5) < ((29 * 512) ^ 29 * 512) ^ 5 := by
    decide
  have hbase_lt : rpow 2 39 < rpow (rpow A 29 * rpow B 1) 5 := by
    have hAB_eq : rpow (rpow A 29 * rpow B 1) 5 =
        ((((29 * 512) ^ 29 * 512) ^ 5 : Nat) : Rat) /
        (((((30 * 382) ^ 29 * (30 * 130)) ^ 5) : Nat) : Rat) := by
      dsimp only [A, B]
      rw [rpow_div _ _ (by grind) 29, rpow_div _ _ (by grind) 1]
      have hnum1 : rpow ((29 : Rat) * 512) 29 = (((29 * 512) ^ 29 : Nat) : Rat) := by
        have : (29 : Rat) * 512 = ((29 * 512 : Nat) : Rat) := by grind
        rw [this, rpow_natCast]
      have hden1 : rpow ((30 : Rat) * 382) 29 = (((30 * 382) ^ 29 : Nat) : Rat) := by
        have : (30 : Rat) * 382 = ((30 * 382 : Nat) : Rat) := by grind
        rw [this, rpow_natCast]
      have hnum2 : rpow ((1 : Rat) * 512) 1 = ((512 : Nat) : Rat) := by
        simp only [rpow_succ, rpow_zero]; grind
      have hden2 : rpow ((30 : Rat) * 130) 1 = ((30 * 130 : Nat) : Rat) := by
        simp only [rpow_succ, rpow_zero]; grind
      have h29_eq : ((29 : Nat) : Rat) * ((512 : Nat) : Rat) = (29 : Rat) * 512 := by grind
      have h30_eq : ((30 : Nat) : Rat) * ((382 : Nat) : Rat) = (30 : Rat) * 382 := by grind
      have h1_eq : ((1 : Nat) : Rat) * ((512 : Nat) : Rat) = (1 : Rat) * 512 := by grind
      have h130_eq : ((30 : Nat) : Rat) * ((130 : Nat) : Rat) = (30 : Rat) * 130 := by grind
      rw [h29_eq, h30_eq, h1_eq, h130_eq, hnum1, hden1, hnum2, hden2]
      have hprod_div :
          ((((29 * 512) ^ 29 : Nat) : Rat) / (((30 * 382) ^ 29 : Nat) : Rat)) *
          (((512 : Nat) : Rat) / ((30 * 130 : Nat) : Rat)) =
          ((((29 * 512) ^ 29 * 512 : Nat) : Rat)) / ((((30 * 382) ^ 29 * (30 * 130) : Nat) : Rat)) := by
        have hb1 : (((30 * 382) ^ 29 : Nat) : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos (by decide))
        have hb2 : ((30 * 130 : Nat) : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_pos_of_nat_pos (by decide))
        have hbb : ((((30 * 382) ^ 29 * (30 * 130) : Nat) : Rat)) ≠ 0 :=
          rat_ne_zero_of_pos (rat_pos_of_nat_pos (by decide))
        have hmul :
            (((((29 * 512) ^ 29 : Nat) : Rat) / (((30 * 382) ^ 29 : Nat) : Rat)) *
             (((512 : Nat) : Rat) / ((30 * 130 : Nat) : Rat))) *
            ((((30 * 382) ^ 29 * (30 * 130) : Nat) : Rat)) =
            (((((29 * 512) ^ 29 * 512 : Nat) : Rat)) / ((((30 * 382) ^ 29 * (30 * 130) : Nat) : Rat))) *
            ((((30 * 382) ^ 29 * (30 * 130) : Nat) : Rat)) := by
          rw [rat_div_mul_cancel hbb]
          have hcastD : ((((30 * 382) ^ 29 * (30 * 130) : Nat) : Rat)) =
              (((30 * 382) ^ 29 : Nat) : Rat) * ((30 * 130 : Nat) : Rat) := by grind
          have hcastN : ((((29 * 512) ^ 29 * 512 : Nat) : Rat)) =
              (((29 * 512) ^ 29 : Nat) : Rat) * ((512 : Nat) : Rat) := by grind
          rw [hcastD, hcastN]
          have hL :
              ((((29 * 512) ^ 29 : Nat) : Rat) / (((30 * 382) ^ 29 : Nat) : Rat)) *
              (((512 : Nat) : Rat) / ((30 * 130 : Nat) : Rat)) *
              ((((30 * 382) ^ 29 : Nat) : Rat) * ((30 * 130 : Nat) : Rat)) =
              (((((29 * 512) ^ 29 : Nat) : Rat) / (((30 * 382) ^ 29 : Nat) : Rat)) *
                (((30 * 382) ^ 29 : Nat) : Rat)) *
              ((((512 : Nat) : Rat) / ((30 * 130 : Nat) : Rat)) * ((30 * 130 : Nat) : Rat)) := by grind
          rw [hL, rat_div_mul_cancel hb1, rat_div_mul_cancel hb2]
        have h4 := congrArg (fun z => z * ((((30 * 382) ^ 29 * (30 * 130) : Nat) : Rat))⁻¹) hmul
        simp only [Rat.mul_assoc, Rat.mul_inv_cancel _ hbb, Rat.mul_one] at h4
        grind
      rw [hprod_div, rpow_div _ _ (rat_ne_zero_of_pos (rat_pos_of_nat_pos (by decide))) 5,
          rpow_natCast, rpow_natCast]
    rw [hAB_eq]
    have h239 : rpow (2 : Rat) 39 = ((2 ^ 39 : Nat) : Rat) := rpow_natCast 2 39
    rw [h239]
    have hD_pos : (0 : Rat) < (((((30 * 382) ^ 29 * (30 * 130)) ^ 5) : Nat) : Rat) :=
      rat_pos_of_nat_pos (by decide)
    have hD_ne : (((((30 * 382) ^ 29 * (30 * 130)) ^ 5) : Nat) : Rat) ≠ 0 := rat_ne_zero_of_pos hD_pos
    have hnum_R : ((2 ^ 39 : Nat) : Rat) * (((((30 * 382) ^ 29 * (30 * 130)) ^ 5) : Nat) : Rat) <
        ((((29 * 512) ^ 29 * 512) ^ 5 : Nat) : Rat) := by
      have := Rat.natCast_lt_natCast.mpr hnum_nat
      grind
    have hdiff := Rat.mul_pos (by grind : 0 < ((((29 * 512) ^ 29 * 512) ^ 5 : Nat) : Rat) -
        ((2 ^ 39 : Nat) : Rat) * (((((30 * 382) ^ 29 * (30 * 130)) ^ 5) : Nat) : Rat))
        (rat_inv_pos hD_pos)
    have hid :
        (((((29 * 512) ^ 29 * 512) ^ 5 : Nat) : Rat) -
         ((2 ^ 39 : Nat) : Rat) * (((((30 * 382) ^ 29 * (30 * 130)) ^ 5) : Nat) : Rat)) *
        (((((30 * 382) ^ 29 * (30 * 130)) ^ 5) : Nat) : Rat)⁻¹ =
        ((((29 * 512) ^ 29 * 512) ^ 5 : Nat) : Rat) / (((((30 * 382) ^ 29 * (30 * 130)) ^ 5) : Nat) : Rat) -
        ((2 ^ 39 : Nat) : Rat) := by
      rw [Rat.div_def]
      have : (((((29 * 512) ^ 29 * 512) ^ 5 : Nat) : Rat) -
          ((2 ^ 39 : Nat) : Rat) * (((((30 * 382) ^ 29 * (30 * 130)) ^ 5) : Nat) : Rat)) *
          (((((30 * 382) ^ 29 * (30 * 130)) ^ 5) : Nat) : Rat)⁻¹ =
          ((((29 * 512) ^ 29 * 512) ^ 5 : Nat) : Rat) * (((((30 * 382) ^ 29 * (30 * 130)) ^ 5) : Nat) : Rat)⁻¹ -
          ((2 ^ 39 : Nat) : Rat) * ((((((30 * 382) ^ 29 * (30 * 130)) ^ 5) : Nat) : Rat) *
            (((((30 * 382) ^ 29 * (30 * 130)) ^ 5) : Nat) : Rat)⁻¹) := by grind
      rw [this, Rat.mul_inv_cancel _ hD_ne, Rat.mul_one]
    grind
  have hstrict_M : rpow (rpow 2 39) M < rpow (rpow (rpow A 29 * rpow B 1) 5) M :=
    rpow_lt_rpow (rpow_nonneg (by grind : (0 : Rat) ≤ 2) 39) hbase_lt hM
  have hfw150 := rpow_le_rpow
    (Rat.mul_nonneg
      (Rat.mul_nonneg
        (rpow_nonneg (rat_div_nonneg (Rat.mul_nonneg (rat_nonneg_of_nat _) (rat_nonneg_of_nat 512))
          (Rat.mul_nonneg (rat_nonneg_of_nat M) (rat_nonneg_of_nat _))) _)
        (rpow_nonneg (rat_div_nonneg (Rat.mul_nonneg (rat_nonneg_of_nat _) (rat_nonneg_of_nat 512))
          (Rat.mul_nonneg (rat_nonneg_of_nat M) (rat_nonneg_of_nat _))) _))
      (finProdInvFreq_nonneg M c))
    hfw 150
  rw [rpow_mul_base] at hfw150
  have hent_pos : 0 < rpow (finProdInvFreq M c) 150 := rpow_pos (finProdInvFreq_pos M hM c) 150
  have hkl150 : rpow (rpow 2 39) M <
      rpow (rpow (((finSumWhere (fun i => !isRare i) c : Rat) * (512 : Rat)) /
                  ((M : Rat) * ((512 - finCountWhere isRare : Nat) : Rat)))
                 (finSumWhere (fun i => !isRare i) c) *
            rpow (((finSumWhere isRare c : Rat) * (512 : Rat)) /
                  ((M : Rat) * (finCountWhere isRare : Rat)))
                 (finSumWhere isRare c)) 150 := by
    have : 30 * 5 = 150 := rfl
    rw [this] at hmono5
    grind
  have hmul_strict := Rat.mul_pos (by grind : 0 <
      rpow (rpow (((finSumWhere (fun i => !isRare i) c : Rat) * (512 : Rat)) /
                  ((M : Rat) * ((512 - finCountWhere isRare : Nat) : Rat)))
                 (finSumWhere (fun i => !isRare i) c) *
            rpow (((finSumWhere isRare c : Rat) * (512 : Rat)) /
                  ((M : Rat) * (finCountWhere isRare : Rat)))
                 (finSumWhere isRare c)) 150 - rpow (rpow 2 39) M) hent_pos
  grind

/-- Optimal-escape `Pair-tANS` kill gate: even after fixing the frequency-floor bug completely
    (attaining raw pair Shannon entropy `rawRate ≥ 2807/1000` bpw at `15.24 dB` SQNR), adding
    `g = 128` FP16 scales (`1/8 bpw`) and any `hdrOverhead ≥ 0` exceeds `2.70 bpw` and fails
    the `≥ 0.30 bpw` savings gate against `3.00 bpw L5-D8`. -/
theorem optimal_pair_tans_fails_gate (rawRate hdrOverhead : Rat)
    (hraw : (2807 : Rat) / 1000 ≤ rawRate) (hhdr : 0 ≤ hdrOverhead) :
    (27 : Rat) / 10 < ecE8NetRate rawRate (fp16ScaleOverhead 128) hdrOverhead ∧
    (3 : Rat) - ecE8NetRate rawRate (fp16ScaleOverhead 128) hdrOverhead < (3 : Rat) / 10 := by
  unfold ecE8NetRate fp16ScaleOverhead
  have h128 : (16 : Rat) / ((128 : Nat) : Rat) = (1 : Rat) / 8 := by grind
  rw [h128]
  constructor <;> grind
