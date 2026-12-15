import QuantGeometryCoreDefs

/-!
# QuantGeometryCoreProofs
Complete, machine-checked Pure-`Init` Lean 4 proofs (ZERO Mathlib, ZERO `sorry`,
ZERO `native_decide`, ZERO custom axioms) matching `QuantGeometryCoreSpec.lean`
declaration-for-declaration.
-/

open ExactPrelude

/-! ### Private Algebraic & Combinatorial Helpers -/

private theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  have hbne : b ≠ 0 := by grind
  rw [Rat.div_def]
  have hinv : 0 < b⁻¹ := Classical.byContradiction fun hle => by
    have hle' : b⁻¹ ≤ 0 := by grind
    have hmul : b * b⁻¹ ≤ 0 := by
      have : 0 ≤ b * (-b⁻¹) := Rat.mul_nonneg (by grind) (by grind)
      grind
    rw [Rat.mul_inv_cancel b hbne] at hmul
    grind
  exact Rat.mul_pos ha hinv

private theorem rat_div_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  by_cases ha0 : a = 0
  · subst ha0; grind
  · have hpos : 0 < a := by grind
    have := rat_div_pos hpos hb
    grind

private theorem rat_div_lt_div_of_lt {a b c : Rat} (hab : a < b) (hc : 0 < c) : a / c < b / c := by
  have hdiff : 0 < (b - a) / c := rat_div_pos (by grind) hc
  have hsub : (b - a) / c = b / c - a / c := by
    rw [Rat.div_def, Rat.div_def, Rat.div_def]; grind
  grind

private theorem rat_div_le_div_of_le {a b c : Rat} (hab : a ≤ b) (hc : 0 < c) : a / c ≤ b / c := by
  by_cases heq : a = b
  · subst heq; exact Rat.le_refl
  · have hlt : a < b := by grind
    have := rat_div_lt_div_of_lt hlt hc
    grind

private theorem rat_lt_div_iff {a b c : Rat} (hc : 0 < c) : a < b / c ↔ a * c < b := by
  have hcne : c ≠ 0 := by grind
  constructor
  · intro h
    have hmul : 0 < (b / c - a) * c := Rat.mul_pos (by grind) hc
    have hcan : (b / c) * c = b := by rw [Rat.mul_comm]; exact rat_mul_div_cancel hcne
    grind
  · intro h
    have hdiv : (a * c) / c < b / c := rat_div_lt_div_of_lt h hc
    have hcan : (a * c) / c = a := by
      rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel c hcne, Rat.mul_one]
    grind

private theorem rat_div_lt_iff {a b c : Rat} (hc : 0 < c) : a / c < b ↔ a < b * c := by
  have hcne : c ≠ 0 := by grind
  constructor
  · intro h
    have hmul : 0 < (b - a / c) * c := Rat.mul_pos (by grind) hc
    have hcan : (a / c) * c = a := by rw [Rat.mul_comm]; exact rat_mul_div_cancel hcne
    grind
  · intro h
    have hdiv : a / c < (b * c) / c := rat_div_lt_div_of_lt h hc
    have hcan : (b * c) / c = b := by
      rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel c hcne, Rat.mul_one]
    grind

private theorem rat_div_le_iff {a b c : Rat} (hc : 0 < c) : a / c ≤ b ↔ a ≤ b * c := by
  have hcne : c ≠ 0 := by grind
  constructor
  · intro h
    have hmul : 0 ≤ (b - a / c) * c := Rat.mul_nonneg (by grind) (by grind)
    have hcan : (a / c) * c = a := by rw [Rat.mul_comm]; exact rat_mul_div_cancel hcne
    grind
  · intro h
    have hdiv : a / c ≤ (b * c) / c := rat_div_le_div_of_le h hc
    have hcan : (b * c) / c = b := by
      rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel c hcne, Rat.mul_one]
    grind

private theorem rat_le_div_iff {a b c : Rat} (hc : 0 < c) : a ≤ b / c ↔ a * c ≤ b := by
  have hcne : c ≠ 0 := by grind
  constructor
  · intro h
    have hmul : 0 ≤ (b / c - a) * c := Rat.mul_nonneg (by grind) (by grind)
    have hcan : (b / c) * c = b := by rw [Rat.mul_comm]; exact rat_mul_div_cancel hcne
    grind
  · intro h
    have hdiv : (a * c) / c ≤ b / c := rat_div_le_div_of_le h hc
    have hcan : (a * c) / c = a := by
      rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel c hcne, Rat.mul_one]
    grind

private theorem rat_div_eq_iff {a b c : Rat} (hc : c ≠ 0) : a / c = b ↔ a = b * c := by
  constructor
  · intro h
    calc a = (a / c) * c := by rw [Rat.mul_comm, rat_mul_div_cancel hc]
      _ = b * c := by rw [h]
  · intro h
    rw [h, Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel c hc, Rat.mul_one]

private theorem rat_eq_div_iff {a b c : Rat} (hc : c ≠ 0) : a = b / c ↔ a * c = b := by
  constructor
  · intro h; rw [h, Rat.mul_comm, rat_mul_div_cancel hc]
  · intro h; exact ((rat_div_eq_iff hc).mpr h.symm).symm

private theorem rat_eq_of_mul_eq_right {a b c : Rat} (hc : c ≠ 0) (h : a * c = b * c) : a = b := by
  calc a = a * (c * c⁻¹) := by rw [Rat.mul_inv_cancel c hc, Rat.mul_one]
    _ = (a * c) * c⁻¹ := by grind
    _ = (b * c) * c⁻¹ := by rw [h]
    _ = b * (c * c⁻¹) := by grind
    _ = b := by rw [Rat.mul_inv_cancel c hc, Rat.mul_one]

private theorem rat_sq_lt_sq_of_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) :
    a < b ↔ a * a < b * b := by
  constructor
  · intro h
    have h1 : 0 < (b - a) * (b + a) := Rat.mul_pos (by grind) (by grind)
    grind
  · intro h
    exact Classical.byContradiction fun hge => by
      have hle : b ≤ a := by grind
      have h1 : 0 ≤ (a - b) * (a + b) := Rat.mul_nonneg (by grind) (by grind)
      grind

private theorem natCast_succ_rat (n : Nat) : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by grind

private theorem nat_lt_rat_lt {a b : Nat} (h : a < b) : (a : Rat) < (b : Rat) := by
  induction h with
  | refl =>
      rw [natCast_succ_rat]
      grind
  | step _ ih =>
      rw [natCast_succ_rat]
      grind

private theorem dot_sub_left {d : Nat} (x y z : Fin d → Rat) :
    dot (fun i => x i - y i) z = dot x z - dot y z := by
  unfold dot
  rw [sumFin_congr (g := fun i => x i * z i - y i * z i) (fun i => by grind), sumFin_sub]

private theorem dot_sub_right {d : Nat} (x y z : Fin d → Rat) :
    dot x (fun i => y i - z i) = dot x y - dot x z := by
  rw [dot_comm, dot_sub_left, dot_comm y x, dot_comm z x]

private theorem dot_scale_right {d : Nat} (c : Rat) (x y : Fin d → Rat) :
    dot x (fun i => c * y i) = c * dot x y := by
  rw [dot_comm, dot_scale_left, dot_comm]

private theorem sumFin_swap : {m n : Nat} → (f : Fin m → Fin n → Rat) →
    sumFin (fun i => sumFin (fun j => f i j)) = sumFin (fun j => sumFin (fun i => f i j))
  | 0, n, _ => by
      simp only [sumFin]
      rw [sumFin_congr (g := fun _ => (0 : Rat)) (fun _ => rfl), sumFin_const_zero]
  | m + 1, n, f => by
      simp only [sumFin]
      rw [sumFin_swap (fun i j => f i.succ j), ← sumFin_add]

private theorem sumFin_const : {n : Nat} → (c : Rat) →
    sumFin (fun (_ : Fin n) => c) = (n : Rat) * c
  | 0, _ => by simp [sumFin]
  | n + 1, c => by
      simp only [sumFin, sumFin_const (n := n) c, natCast_succ_rat]
      grind

private theorem expect_sub {n : Nat} (p f g : Fin n → Rat) :
    expect p (fun i => f i - g i) = expect p f - expect p g := by
  unfold expect
  rw [sumFin_congr (g := fun i => p i * f i - p i * g i) (fun i => by grind), sumFin_sub]

private theorem expect_scale {n : Nat} (p f : Fin n → Rat) (c : Rat) :
    expect p (fun i => c * f i) = c * expect p f := by
  unfold expect
  rw [← sumFin_mul_left c]
  exact sumFin_congr (fun i => by grind)

private theorem expect_nonneg {n : Nat} {p f : Fin n → Rat}
    (hp : IsProbDist p) (hf : ∀ i, 0 ≤ f i) : 0 ≤ expect p f :=
  sumFin_nonneg (fun i => Rat.mul_nonneg (hp.nonneg i) (hf i))

private theorem expect_le_expect {n : Nat} {p f g : Fin n → Rat}
    (hp : IsProbDist p) (hfg : ∀ i, f i ≤ g i) : expect p f ≤ expect p g := by
  have hnn : 0 ≤ expect p (fun i => g i - f i) :=
    expect_nonneg hp (fun i => by have := hfg i; grind)
  rw [expect_sub] at hnn
  grind

private theorem expect_sq_ge_sq_expect {n : Nat} {p : Fin n → Rat} (hp : IsProbDist p)
    (f : Fin n → Rat) : expect p f * expect p f ≤ expect p (fun i => f i * f i) := by
  let μ := expect p f
  have hnn : 0 ≤ expect p (fun i => (f i - μ) * (f i - μ)) :=
    expect_nonneg hp (fun i => sq_nonneg (f i - μ))
  have hexp : expect p (fun i => (f i - μ) * (f i - μ)) =
      expect p (fun i => f i * f i) - 2 * μ * expect p f + μ * μ := by
    have h1 : expect p (fun i => (f i - μ) * (f i - μ)) =
        expect p (fun i => (f i * f i - (2 * μ) * f i) + μ * μ) := by
      unfold expect; exact sumFin_congr (fun i => by grind)
    rw [h1, expect_add, expect_sub, expect_scale, expect_const hp]
  rw [hexp] at hnn
  grind

/-! ### Helpers for Group 1 (`U1.2`) -/

private theorem rm14_even_aux (a0 a1 a2 a3 a4 : Bool) :
    boolWt (rm14Codeword (fun k =>
      match k with
      | ⟨0, _⟩ => a0
      | ⟨1, _⟩ => a1
      | ⟨2, _⟩ => a2
      | ⟨3, _⟩ => a3
      | ⟨4, _⟩ => a4)) % 2 = 0 := by
  cases a0 <;> cases a1 <;> cases a2 <;> cases a3 <;> cases a4 <;> decide

private theorem rm14_eval_basis (a : Fin 5 → Bool) :
    rm14Codeword a ⟨0, by decide⟩ = a 0 ∧
    rm14Codeword a ⟨1, by decide⟩ = xor (a 0) (a 1) ∧
    rm14Codeword a ⟨2, by decide⟩ = xor (a 0) (a 2) ∧
    rm14Codeword a ⟨4, by decide⟩ = xor (a 0) (a 3) ∧
    rm14Codeword a ⟨8, by decide⟩ = xor (a 0) (a 4) := by
  unfold rm14Codeword
  have hb0 : bit4 ⟨0, by decide⟩ 0 = false ∧ bit4 ⟨0, by decide⟩ 1 = false ∧
      bit4 ⟨0, by decide⟩ 2 = false ∧ bit4 ⟨0, by decide⟩ 3 = false := by decide
  have hb1 : bit4 ⟨1, by decide⟩ 0 = true ∧ bit4 ⟨1, by decide⟩ 1 = false ∧
      bit4 ⟨1, by decide⟩ 2 = false ∧ bit4 ⟨1, by decide⟩ 3 = false := by decide
  have hb2 : bit4 ⟨2, by decide⟩ 0 = false ∧ bit4 ⟨2, by decide⟩ 1 = true ∧
      bit4 ⟨2, by decide⟩ 2 = false ∧ bit4 ⟨2, by decide⟩ 3 = false := by decide
  have hb4 : bit4 ⟨4, by decide⟩ 0 = false ∧ bit4 ⟨4, by decide⟩ 1 = false ∧
      bit4 ⟨4, by decide⟩ 2 = true ∧ bit4 ⟨4, by decide⟩ 3 = false := by decide
  have hb8 : bit4 ⟨8, by decide⟩ 0 = false ∧ bit4 ⟨8, by decide⟩ 1 = false ∧
      bit4 ⟨8, by decide⟩ 2 = false ∧ bit4 ⟨8, by decide⟩ 3 = true := by decide
  rw [hb0.1, hb0.2.1, hb0.2.2.1, hb0.2.2.2,
      hb1.1, hb1.2.1, hb1.2.2.1, hb1.2.2.2,
      hb2.1, hb2.2.1, hb2.2.2.1, hb2.2.2.2,
      hb4.1, hb4.2.1, hb4.2.2.1, hb4.2.2.2,
      hb8.1, hb8.2.1, hb8.2.2.1, hb8.2.2.2]
  simp

private theorem r4Word_bits (c0 b1 b2 b3 : Bool) :
    ((b2n c0 + 2 * b2n b1 + 4 * b2n b2 + 8 * b2n b3) % 2 == 1) = c0 ∧
    (((b2n c0 + 2 * b2n b1 + 4 * b2n b2 + 8 * b2n b3) / 2) % 2 == 1) = b1 ∧
    ((((b2n c0 + 2 * b2n b1 + 4 * b2n b2 + 8 * b2n b3) / 2) / 2) % 2 == 1) = b2 := by
  cases c0 <;> cases b1 <;> cases b2 <;> cases b3 <;> decide

/-- Direct finite bijection invariance of `boolWt` on `Fin n` via `n`-step counting. -/
private def countList {α : Type} (p : α → Bool) : List α → Nat
  | [] => 0
  | x :: xs => (if p x then 1 else 0) + countList p xs

private theorem nodup_map_of_inj {α β : Type} (f : α → β)
    (hinj : ∀ x y, f x = f y → x = y) : ∀ {l : List α}, l.Nodup → (l.map f).Nodup
  | [], _ => List.nodup_nil
  | x :: xs, h => by
      rw [List.nodup_cons] at h
      rw [List.map_cons, List.nodup_cons]
      refine ⟨?_, nodup_map_of_inj f hinj h.2⟩
      intro hmem
      rw [List.mem_map] at hmem
      rcases hmem with ⟨y, hy, hfy⟩
      exact h.1 ((hinj y x hfy) ▸ hy)

private theorem boolWt_eq_countFin : {n : Nat} → (f : Fin n → Bool) →
    boolWt f = countList f (List.finRange n)
  | 0, _ => rfl
  | n + 1, f => by
      simp only [boolWt, List.finRange_succ, countList]
      have hmap : ∀ (l : List (Fin n)),
          countList f (l.map Fin.succ) = countList (fun i => f i.succ) l := by
        intro l
        induction l with
        | nil => rfl
        | cons x xs ih => simp [countList, ih]
      rw [hmap, boolWt_eq_countFin (fun i => f i.succ)]

private theorem countList_map {α β : Type} (p : β → Bool) (g : α → β) (l : List α) :
    countList p (l.map g) = countList (fun x => p (g x)) l := by
  induction l with
  | nil => rfl
  | cons x xs ih => simp [countList, ih]

private theorem countList_perm_eq {α : Type} (p : α → Bool) {l1 l2 : List α}
    (h : List.Perm l1 l2) : countList p l1 = countList p l2 := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp [countList, ih]
  | swap x y l => simp [countList]; omega
  | trans _ _ ih1 ih2 => omega

private theorem perm_finRange_of_bijective {n : Nat} (e : Fin n → Fin n)
    (eInv : Fin n → Fin n) (hl : ∀ x, eInv (e x) = x) (hr : ∀ y, e (eInv y) = y) :
    List.Perm ((List.finRange n).map e) (List.finRange n) := by
  have hnd1 : ((List.finRange n).map e).Nodup :=
    nodup_map_of_inj e (fun x y hxy => by
      have := congrArg eInv hxy; rw [hl x, hl y] at this; exact this) (List.nodup_finRange n)
  have hnd2 : (List.finRange n).Nodup := List.nodup_finRange n
  rw [List.perm_ext_iff_of_nodup hnd1 hnd2]
  intro y
  simp only [List.mem_map, List.mem_finRange, true_and, iff_true]
  exact ⟨eInv y, hr y⟩

private theorem boolWt_comp_bijective {n : Nat} (f : Fin n → Bool)
    (e eInv : Fin n → Fin n) (hl : ∀ x, eInv (e x) = x) (hr : ∀ y, e (eInv y) = y) :
    boolWt (fun x => f (e x)) = boolWt f := by
  rw [boolWt_eq_countFin, boolWt_eq_countFin, ← countList_map]
  exact countList_perm_eq f (perm_finRange_of_bijective e eInv hl hr)

/-- Fast table-driven GF(32) representation (zero `Nat.xor` in kernel WHNF). -/
private def gf32Exp (k : Nat) : Fin 32 :=
  match k % 31 with
  | 0 => ⟨1, by decide⟩ | 1 => ⟨2, by decide⟩ | 2 => ⟨4, by decide⟩ | 3 => ⟨8, by decide⟩
  | 4 => ⟨16, by decide⟩ | 5 => ⟨5, by decide⟩ | 6 => ⟨10, by decide⟩ | 7 => ⟨20, by decide⟩
  | 8 => ⟨13, by decide⟩ | 9 => ⟨26, by decide⟩ | 10 => ⟨17, by decide⟩ | 11 => ⟨7, by decide⟩
  | 12 => ⟨14, by decide⟩ | 13 => ⟨28, by decide⟩ | 14 => ⟨29, by decide⟩ | 15 => ⟨31, by decide⟩
  | 16 => ⟨27, by decide⟩ | 17 => ⟨19, by decide⟩ | 18 => ⟨3, by decide⟩ | 19 => ⟨6, by decide⟩
  | 20 => ⟨12, by decide⟩ | 21 => ⟨24, by decide⟩ | 22 => ⟨21, by decide⟩ | 23 => ⟨15, by decide⟩
  | 24 => ⟨30, by decide⟩ | 25 => ⟨25, by decide⟩ | 26 => ⟨23, by decide⟩ | 27 => ⟨11, by decide⟩
  | 28 => ⟨22, by decide⟩ | 29 => ⟨9, by decide⟩ | _ => ⟨18, by decide⟩

private def gf32Log (a : Fin 32) : Nat :=
  match a.val with
  | 1 => 0 | 2 => 1 | 3 => 18 | 4 => 2 | 5 => 5 | 6 => 19 | 7 => 11
  | 8 => 3 | 9 => 29 | 10 => 6 | 11 => 27 | 12 => 20 | 13 => 8 | 14 => 12 | 15 => 23
  | 16 => 4 | 17 => 10 | 18 => 30 | 19 => 17 | 20 => 7 | 21 => 22 | 22 => 28 | 23 => 26
  | 24 => 21 | 25 => 25 | 26 => 9 | 27 => 16 | 28 => 13 | 29 => 14 | 30 => 24 | 31 => 15
  | _ => 0

private def gf32MulFast (a b : Fin 32) : Fin 32 :=
  if a.val = 0 ∨ b.val = 0 then ⟨0, by decide⟩ else gf32Exp (gf32Log a + gf32Log b)

private def gf32TraceFast (a : Fin 32) : Bool :=
  (a.val % 2) != ((a.val / 8) % 2)

private def gf32CubeFast (a : Fin 32) : Fin 32 :=
  if a.val = 0 then ⟨0, by decide⟩ else gf32Exp (3 * gf32Log a)

private theorem gf32Mul_eq_fast (a b : Fin 32) : gf32Mul a b = gf32MulFast a b := by
  revert a b; decide

private theorem gf32Trace_eq_fast (a : Fin 32) : gf32Trace a = gf32TraceFast a := by
  revert a; decide

private theorem gf32Trace_xor (a b : Fin 32) :
    gf32TraceFast ⟨(a.val ^^^ b.val) % 32, Nat.mod_lt _ (by decide)⟩ =
      xor (gf32TraceFast a) (gf32TraceFast b) := by
  revert a b; decide

private theorem gf32Log_gf32Exp (k : Fin 31) : gf32Log (gf32Exp k.val) = k.val := by
  revert k; decide

private theorem gf32Exp_ne_zero (k : Fin 31) : (gf32Exp k.val).val ≠ 0 := by
  revert k; decide

private theorem gf32Mul_comm (a b : Fin 32) : gf32Mul a b = gf32Mul b a := by
  rw [gf32Mul_eq_fast, gf32Mul_eq_fast]
  unfold gf32MulFast
  by_cases ha : a.val = 0
  · simp [ha]
  · by_cases hb : b.val = 0
    · simp [hb]
    · simp only [ha, hb, or_self, ↓reduceIte, Nat.add_comm]

private theorem gf32Mul_one_left (a : Fin 32) : gf32Mul ⟨1, by decide⟩ a = a := by
  rw [gf32Mul_eq_fast]
  revert a; decide

private theorem gf32Mul_assoc (a b c : Fin 32) :
    gf32Mul (gf32Mul a b) c = gf32Mul a (gf32Mul b c) := by
  rw [gf32Mul_eq_fast, gf32Mul_eq_fast, gf32Mul_eq_fast, gf32Mul_eq_fast]
  unfold gf32MulFast
  by_cases ha : a.val = 0
  · simp [ha]
  · by_cases hb : b.val = 0
    · simp [hb]
    · by_cases hc : c.val = 0
      · simp [hc]
      · simp only [ha, hb, hc, or_self, ↓reduceIte]
        have hab_ne : (gf32Exp (gf32Log a + gf32Log b)).val ≠ 0 := by
          have hmod := gf32Exp_ne_zero ⟨(gf32Log a + gf32Log b) % 31, Nat.mod_lt _ (by decide)⟩
          have heq : gf32Exp (gf32Log a + gf32Log b) = gf32Exp ((gf32Log a + gf32Log b) % 31) := by
            unfold gf32Exp; simp
          rw [heq]; exact hmod
        have hbc_ne : (gf32Exp (gf32Log b + gf32Log c)).val ≠ 0 := by
          have hmod := gf32Exp_ne_zero ⟨(gf32Log b + gf32Log c) % 31, Nat.mod_lt _ (by decide)⟩
          have heq : gf32Exp (gf32Log b + gf32Log c) = gf32Exp ((gf32Log b + gf32Log c) % 31) := by
            unfold gf32Exp; simp
          rw [heq]; exact hmod
        simp only [hab_ne, hbc_ne, or_self, ↓reduceIte]
        have hlab : gf32Log (gf32Exp (gf32Log a + gf32Log b)) = (gf32Log a + gf32Log b) % 31 := by
          have heq : gf32Exp (gf32Log a + gf32Log b) = gf32Exp ((gf32Log a + gf32Log b) % 31) := by
            unfold gf32Exp; simp
          rw [heq]
          exact gf32Log_gf32Exp ⟨(gf32Log a + gf32Log b) % 31, Nat.mod_lt _ (by decide)⟩
        have hlbc : gf32Log (gf32Exp (gf32Log b + gf32Log c)) = (gf32Log b + gf32Log c) % 31 := by
          have heq : gf32Exp (gf32Log b + gf32Log c) = gf32Exp ((gf32Log b + gf32Log c) % 31) := by
            unfold gf32Exp; simp
          rw [heq]
          exact gf32Log_gf32Exp ⟨(gf32Log b + gf32Log c) % 31, Nat.mod_lt _ (by decide)⟩
        rw [hlab, hlbc]
        unfold gf32Exp
        have hmod_eq : ((gf32Log a + gf32Log b) % 31 + gf32Log c) % 31 =
            (gf32Log a + (gf32Log b + gf32Log c) % 31) % 31 := by omega
        rw [hmod_eq]

private theorem gf32Pow_fast (a : Fin 32) (ha : a.val ≠ 0) :
    ∀ n : Nat, gf32Pow a n = gf32Exp (n * gf32Log a)
  | 0 => by simp [gf32Pow, gf32Exp]
  | n + 1 => by
      simp only [gf32Pow, gf32Pow_fast a ha n, gf32Mul_eq_fast]
      unfold gf32MulFast
      have hne : (gf32Exp (n * gf32Log a)).val ≠ 0 := by
        have hmod := gf32Exp_ne_zero ⟨(n * gf32Log a) % 31, Nat.mod_lt _ (by decide)⟩
        have heq : gf32Exp (n * gf32Log a) = gf32Exp ((n * gf32Log a) % 31) := by
          unfold gf32Exp; simp
        rw [heq]; exact hmod
      simp only [ha, hne, or_self, ↓reduceIte]
      have hl : gf32Log (gf32Exp (n * gf32Log a)) = (n * gf32Log a) % 31 := by
        have heq : gf32Exp (n * gf32Log a) = gf32Exp ((n * gf32Log a) % 31) := by
          unfold gf32Exp; simp
        rw [heq]
        exact gf32Log_gf32Exp ⟨(n * gf32Log a) % 31, Nat.mod_lt _ (by decide)⟩
      rw [hl]
      unfold gf32Exp
      have hm : (gf32Log a + n * gf32Log a % 31) % 31 = ((n + 1) * gf32Log a) % 31 := by
        rw [Nat.add_mul, Nat.one_mul]; omega
      rw [hm]

private theorem gf32Pow_three_eq_fast (a : Fin 32) : gf32Pow a 3 = gf32CubeFast a := by
  by_cases ha : a.val = 0
  · have : a = ⟨0, by decide⟩ := Fin.ext ha
    subst this; decide
  · rw [gf32Pow_fast a ha 3]
    unfold gf32CubeFast; simp [ha]

private def gf32CubeRoot (β : Fin 32) : Fin 32 :=
  gf32Exp (21 * gf32Log β)

private def gf32Inv (α : Fin 32) : Fin 32 :=
  gf32Exp (30 * gf32Log α)

private theorem gf32_cube_bijection (β : Fin 32) (hβ : β.val ≠ 0) :
    let α := gf32CubeRoot β
    let αInv := gf32Inv α
    gf32Mul α αInv = ⟨1, by decide⟩ ∧
    gf32Mul αInv α = ⟨1, by decide⟩ ∧
    gf32Pow α 3 = β := by
  dsimp only
  rw [gf32Mul_eq_fast, gf32Mul_eq_fast, gf32Pow_three_eq_fast]
  revert β hβ; decide

private theorem gf32Pow_three_mul (a b : Fin 32) :
    gf32Pow (gf32Mul a b) 3 = gf32Mul (gf32Pow a 3) (gf32Pow b 3) := by
  rw [gf32Pow_three_eq_fast, gf32Pow_three_eq_fast, gf32Pow_three_eq_fast,
      gf32Mul_eq_fast, gf32Mul_eq_fast]
  revert a b; decide

private def dualEBCHWtOneFast (γ : Fin 32) (c : Bool) : Nat :=
  boolWt (fun x : Fin 32 => xor (xor (gf32TraceFast (gf32CubeFast x)) (gf32TraceFast (gf32MulFast γ x))) c)

private def dualEBCHWtZeroFast (γ : Fin 32) (c : Bool) : Nat :=
  boolWt (fun x : Fin 32 => xor (gf32TraceFast (gf32MulFast γ x)) c)

private theorem dualEBCHWt_one_eq_fast (γ : Fin 32) (c : Bool) :
    dualEBCHWt ⟨1, by decide⟩ γ c = dualEBCHWtOneFast γ c := by
  unfold dualEBCHWt dualEBCHWtOneFast dualEBCHCodeword
  congr 1; funext x
  rw [gf32Trace_eq_fast, gf32Trace_xor, gf32Mul_one_left, gf32Pow_three_eq_fast, gf32Mul_eq_fast]

private theorem dualEBCHWt_zero_eq_fast (γ : Fin 32) (c : Bool) :
    dualEBCHWt ⟨0, by decide⟩ γ c = dualEBCHWtZeroFast γ c := by
  unfold dualEBCHWt dualEBCHWtZeroFast dualEBCHCodeword
  congr 1; funext x
  have hz : gf32Mul ⟨0, by decide⟩ (gf32Pow x 3) = ⟨0, by decide⟩ := by
    rw [gf32Mul_eq_fast]; unfold gf32MulFast; simp
  rw [gf32Trace_eq_fast, gf32Trace_xor, hz, gf32Mul_eq_fast]
  have htr0 : gf32TraceFast ⟨0, by decide⟩ = false := rfl
  rw [htr0]; simp

private theorem dualEBCHCodeword_congr {a1 a2 b1 b2 : Fin 32} {c : Bool}
    (ha : a1 = a2) (hb : b1 = b2)
    (h1 : (a1.val ^^^ b1.val) % 32 < 32) (h2 : (a2.val ^^^ b2.val) % 32 < 32) :
    xor (gf32Trace ⟨(a1.val ^^^ b1.val) % 32, h1⟩) c =
      xor (gf32Trace ⟨(a2.val ^^^ b2.val) % 32, h2⟩) c := by
  subst ha; subst hb; rfl

private theorem dualEBCHCodeword_scale (β γ x : Fin 32) (c : Bool) (hβ : β.val ≠ 0) :
    let α := gf32CubeRoot β
    let αInv := gf32Inv α
    dualEBCHCodeword β γ c x =
      dualEBCHCodeword ⟨1, by decide⟩ (gf32Mul γ αInv) c (gf32Mul α x) := by
  intro α αInv
  obtain ⟨_, hαL, hcube⟩ := gf32_cube_bijection β hβ
  have h1 : gf32Mul β (gf32Pow x 3) = gf32Mul ⟨1, by decide⟩ (gf32Pow (gf32Mul α x) 3) := by
    rw [gf32Mul_one_left, gf32Pow_three_mul, hcube]
  have h2 : gf32Mul γ x = gf32Mul (gf32Mul γ αInv) (gf32Mul α x) := by
    rw [gf32Mul_assoc, ← gf32Mul_assoc αInv α x, hαL, gf32Mul_one_left]
  exact dualEBCHCodeword_congr h1 h2 _ _

private theorem dualEBCHWt_scale (β γ : Fin 32) (c : Bool) (hβ : β.val ≠ 0) :
    let α := gf32CubeRoot β
    let αInv := gf32Inv α
    dualEBCHWt β γ c = dualEBCHWt ⟨1, by decide⟩ (gf32Mul γ αInv) c := by
  intro α αInv
  obtain ⟨hαR, hαL, _⟩ := gf32_cube_bijection β hβ
  unfold dualEBCHWt
  have heq : dualEBCHCodeword β γ c =
      fun x => dualEBCHCodeword ⟨1, by decide⟩ (gf32Mul γ αInv) c (gf32Mul α x) := by
    funext x; exact dualEBCHCodeword_scale β γ x c hβ
  rw [heq]
  exact boolWt_comp_bijective
    (dualEBCHCodeword ⟨1, by decide⟩ (gf32Mul γ αInv) c)
    (fun x => gf32Mul α x)
    (fun y => gf32Mul αInv y)
    (fun x => by rw [← gf32Mul_assoc, hαL, gf32Mul_one_left])
    (fun y => by rw [← gf32Mul_assoc, hαR, gf32Mul_one_left])

private theorem countDualWtForBetaC_go_succ (β : Fin 32) (c : Bool) (w m : Nat) (hm : m < 32) :
    countDualWtForBetaC.go β c w (m + 1) =
      (if dualEBCHWt β ⟨m, hm⟩ c = w then 1 else 0) + countDualWtForBetaC.go β c w m := by
  change (if h : m < 32 then (if dualEBCHWt β ⟨m, h⟩ c = w then 1 else 0) else 0) +
      countDualWtForBetaC.go β c w m = _
  simp only [hm, ↓reduceDIte]

private theorem countDualWtForBetaC_eq_boolWt (β : Fin 32) (c : Bool) (w : Nat) :
    countDualWtForBetaC β c w = boolWt (fun γ : Fin 32 => dualEBCHWt β γ c == w) := by
  have hgo : ∀ (k : Nat) (hk : k ≤ 32),
      countDualWtForBetaC.go β c w k =
      countList (fun γ : Fin 32 => dualEBCHWt β γ c == w)
        ((List.finRange 32).take k) := by
    intro k hk
    induction k with
    | zero => rfl
    | succ m ih =>
        have hm : m < 32 := hk
        rw [List.take_succ_eq_append_getElem (by simp; omega)]
        have hlen : (List.finRange 32)[m]'(by simp; omega) = ⟨m, hm⟩ := by simp
        rw [hlen]
        have happ : ∀ (l : List (Fin 32)) (x : Fin 32),
            countList (fun γ : Fin 32 => dualEBCHWt β γ c == w) (l ++ [x]) =
            (if (dualEBCHWt β x c == w) then 1 else 0) +
              countList (fun γ : Fin 32 => dualEBCHWt β γ c == w) l := by
          intro l x
          induction l with
          | nil => simp [countList]
          | cons y ys ihy => simp [countList, ihy]; omega
        rw [happ, ← ih (Nat.le_of_succ_le hk), countDualWtForBetaC_go_succ β c w m hm]
        by_cases hdw : dualEBCHWt β ⟨m, hm⟩ c = w
        · simp only [hdw, ↓reduceIte, beq_self_eq_true]
        · have hbeq : (dualEBCHWt β ⟨m, hm⟩ c == w) = false := beq_false_of_ne hdw
          simp only [hdw, hbeq, ↓reduceIte, Bool.false_eq_true]
  rw [boolWt_eq_countFin]
  have h32 := hgo 32 (Nat.le_refl 32)
  rw [List.take_of_length_le (by simp)] at h32
  exact h32

private theorem countDualWtForBetaC_scale (β : Fin 32) (c : Bool) (w : Nat) (hβ : β.val ≠ 0) :
    countDualWtForBetaC β c w = countDualWtForBetaC ⟨1, by decide⟩ c w := by
  obtain ⟨hαR, hαL, _⟩ := gf32_cube_bijection β hβ
  let α := gf32CubeRoot β
  let αInv := gf32Inv α
  rw [countDualWtForBetaC_eq_boolWt, countDualWtForBetaC_eq_boolWt]
  have heq : (fun γ : Fin 32 => dualEBCHWt β γ c == w) =
      (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ (gf32Mul γ αInv) c == w) := by
    funext γ
    rw [dualEBCHWt_scale β γ c hβ]
  rw [heq]
  exact boolWt_comp_bijective
    (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ c == w)
    (fun γ => gf32Mul γ αInv)
    (fun δ => gf32Mul δ α)
    (fun γ => by rw [gf32Mul_assoc, hαL, gf32Mul_comm, gf32Mul_one_left])
    (fun δ => by rw [gf32Mul_assoc, hαR, gf32Mul_comm, gf32Mul_one_left])

private theorem dualEBCHWt_one_mod4 (γ : Fin 32) (c : Bool) :
    dualEBCHWt ⟨1, by decide⟩ γ c % 4 = 0 := by
  rw [dualEBCHWt_one_eq_fast]
  revert γ c; decide

private theorem dualEBCHWt_zero_mod4 (γ : Fin 32) (c : Bool) :
    dualEBCHWt ⟨0, by decide⟩ γ c % 4 = 0 := by
  rw [dualEBCHWt_zero_eq_fast]
  revert γ c; decide

private theorem dualEBCH_counts_one :
    countDualWtForBetaC ⟨1, by decide⟩ false 12 + countDualWtForBetaC ⟨1, by decide⟩ true 12 = 16 ∧
    countDualWtForBetaC ⟨1, by decide⟩ false 16 + countDualWtForBetaC ⟨1, by decide⟩ true 16 = 32 ∧
    countDualWtForBetaC ⟨1, by decide⟩ false 20 + countDualWtForBetaC ⟨1, by decide⟩ true 20 = 16 := by
  simp only [countDualWtForBetaC_eq_boolWt, dualEBCHWt_one_eq_fast]
  decide

private theorem dualEBCH_counts_zero :
    countDualWtForBetaC ⟨0, by decide⟩ false 0 + countDualWtForBetaC ⟨0, by decide⟩ true 0 = 1 ∧
    countDualWtForBetaC ⟨0, by decide⟩ false 16 + countDualWtForBetaC ⟨0, by decide⟩ true 16 = 62 ∧
    countDualWtForBetaC ⟨0, by decide⟩ false 32 + countDualWtForBetaC ⟨0, by decide⟩ true 32 = 1 := by
  simp only [countDualWtForBetaC_eq_boolWt, dualEBCHWt_zero_eq_fast]
  decide

private theorem l5Vec_unique (h h' : Bool) (b b' : Fin 32 → Bool) (z z' : Fin 32 → Int)
    (heq : ∀ i : Fin 32, l5Vec h b z i = l5Vec h' b' z' i) :
    h = h' ∧ b = b' ∧ z = z' := by
  have hh : h = h' := by
    have h0 := heq ⟨0, by decide⟩
    unfold l5Vec at h0
    cases h <;> cases h' <;> cases b ⟨0, by decide⟩ <;> cases b' ⟨0, by decide⟩ <;>
      simp at h0 <;> first | rfl | omega
  subst hh
  have hb : b = b' := by
    funext i
    have hi := heq i
    unfold l5Vec at hi
    cases h <;> cases hbi : b i <;> cases hbi' : b' i <;>
      simp [hbi, hbi'] at hi <;> first | rfl | omega
  subst hb
  have hz : z = z' := by
    funext i
    have hi := heq i
    unfold l5Vec at hi
    omega
  exact ⟨rfl, rfl, hz⟩

private theorem sumInt8_unfold (q : Fin 8 → Int) :
    sumInt q = q ⟨0, by decide⟩ + q ⟨1, by decide⟩ + q ⟨2, by decide⟩ + q ⟨3, by decide⟩ +
      q ⟨4, by decide⟩ + q ⟨5, by decide⟩ + q ⟨6, by decide⟩ + q ⟨7, by decide⟩ := by
  change q ⟨0, by decide⟩ + (q ⟨1, by decide⟩ + (q ⟨2, by decide⟩ + (q ⟨3, by decide⟩ +
    (q ⟨4, by decide⟩ + (q ⟨5, by decide⟩ + (q ⟨6, by decide⟩ + (q ⟨7, by decide⟩ + 0))))))) = _
  omega

private theorem normSqInt8_unfold (v : Fin 8 → Int) :
    normSqInt v =
      v ⟨0, by decide⟩ * v ⟨0, by decide⟩ + v ⟨1, by decide⟩ * v ⟨1, by decide⟩ +
      v ⟨2, by decide⟩ * v ⟨2, by decide⟩ + v ⟨3, by decide⟩ * v ⟨3, by decide⟩ +
      v ⟨4, by decide⟩ * v ⟨4, by decide⟩ + v ⟨5, by decide⟩ * v ⟨5, by decide⟩ +
      v ⟨6, by decide⟩ * v ⟨6, by decide⟩ + v ⟨7, by decide⟩ * v ⟨7, by decide⟩ := by
  change v ⟨0, by decide⟩ * v ⟨0, by decide⟩ + (v ⟨1, by decide⟩ * v ⟨1, by decide⟩ +
    (v ⟨2, by decide⟩ * v ⟨2, by decide⟩ + (v ⟨3, by decide⟩ * v ⟨3, by decide⟩ +
    (v ⟨4, by decide⟩ * v ⟨4, by decide⟩ + (v ⟨5, by decide⟩ * v ⟨5, by decide⟩ +
    (v ⟨6, by decide⟩ * v ⟨6, by decide⟩ + (v ⟨7, by decide⟩ * v ⟨7, by decide⟩ + 0))))))) = _
  omega

private theorem phi8_eval (q : Fin 8 → Int) :
    phi8 q ⟨0, by decide⟩ = q ⟨0, by decide⟩ - q ⟨1, by decide⟩ ∧
    phi8 q ⟨1, by decide⟩ = q ⟨0, by decide⟩ + q ⟨1, by decide⟩ ∧
    phi8 q ⟨2, by decide⟩ = q ⟨2, by decide⟩ - q ⟨3, by decide⟩ ∧
    phi8 q ⟨3, by decide⟩ = q ⟨2, by decide⟩ + q ⟨3, by decide⟩ ∧
    phi8 q ⟨4, by decide⟩ = q ⟨4, by decide⟩ - q ⟨5, by decide⟩ ∧
    phi8 q ⟨5, by decide⟩ = q ⟨4, by decide⟩ + q ⟨5, by decide⟩ ∧
    phi8 q ⟨6, by decide⟩ = q ⟨6, by decide⟩ - q ⟨7, by decide⟩ ∧
    phi8 q ⟨7, by decide⟩ = q ⟨6, by decide⟩ + q ⟨7, by decide⟩ :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

private theorem phi8T_eval (v : Fin 8 → Int) :
    phi8T v ⟨0, by decide⟩ = v ⟨0, by decide⟩ + v ⟨1, by decide⟩ ∧
    phi8T v ⟨1, by decide⟩ = v ⟨1, by decide⟩ - v ⟨0, by decide⟩ ∧
    phi8T v ⟨2, by decide⟩ = v ⟨2, by decide⟩ + v ⟨3, by decide⟩ ∧
    phi8T v ⟨3, by decide⟩ = v ⟨3, by decide⟩ - v ⟨2, by decide⟩ ∧
    phi8T v ⟨4, by decide⟩ = v ⟨4, by decide⟩ + v ⟨5, by decide⟩ ∧
    phi8T v ⟨5, by decide⟩ = v ⟨5, by decide⟩ - v ⟨4, by decide⟩ ∧
    phi8T v ⟨6, by decide⟩ = v ⟨6, by decide⟩ + v ⟨7, by decide⟩ ∧
    phi8T v ⟨7, by decide⟩ = v ⟨7, by decide⟩ - v ⟨6, by decide⟩ :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

private theorem one_coord_voronoi_nonneg (w q : Int) (hw1 : -16 ≤ w) (hw2 : w ≤ 15) :
    w * w ≤ (w - 32 * q) * (w - 32 * q) := by
  have hdiff : (w - 32 * q) * (w - 32 * q) - w * w = 32 * q * (32 * q - 2 * w) := by grind
  have hnn : 0 ≤ 32 * q * (32 * q - 2 * w) := by
    by_cases hq0 : q = 0
    · subst hq0; omega
    · by_cases hqp : 1 ≤ q
      · have h1 : 0 ≤ 32 * q := by omega
        have h2 : 0 ≤ 32 * q - 2 * w := by omega
        exact Int.mul_nonneg h1 h2
      · have hqn : q ≤ -1 := by omega
        have h1 : 0 ≤ -(32 * q) := by omega
        have h2 : 0 ≤ -(32 * q - 2 * w) := by omega
        have h3 := Int.mul_nonneg h1 h2
        grind
  omega

private theorem one_coord_voronoi_nonzero (w q : Int) (hw1 : -16 ≤ w) (hw2 : w ≤ 15) (hq : q ≠ 0) :
    w * w + (1024 - 64 * (Int.natAbs w : Int)) ≤ (w - 32 * q) * (w - 32 * q) := by
  have hdiff : (w - 32 * q) * (w - 32 * q) - w * w = 1024 * (q * q) - 64 * (w * q) := by grind
  have habs_w : (Int.natAbs w : Int) = if 0 ≤ w then w else -w := by
    split <;> omega
  by_cases hqp : 1 ≤ q
  · have hq2 : q * q ≥ q := by
      have : 0 ≤ q * (q - 1) := Int.mul_nonneg (by omega) (by omega)
      grind
    have hq1 : 1024 * (q * q) - 64 * (w * q) ≥ 1024 - 64 * (Int.natAbs w : Int) := by
      have hsub : (1024 * (q * q) - 64 * (w * q)) - (1024 - 64 * (Int.natAbs w : Int)) =
          1024 * (q * q - 1) + 64 * ((Int.natAbs w : Int) - w * q) := by grind
      have hlin : (1024 - 64 * (Int.natAbs w : Int)) ≤ (1024 - 64 * w) * q := by
        have hstep1 : 1024 - 64 * (Int.natAbs w : Int) ≤ 1024 - 64 * w := by omega
        have hstep2 : 0 ≤ (1024 - 64 * w) * (q - 1) := Int.mul_nonneg (by omega) (by omega)
        grind
      have hquad : (1024 - 64 * w) * q ≤ 1024 * (q * q) - 64 * (w * q) := by
        have : 0 ≤ 1024 * (q * (q - 1)) := Int.mul_nonneg (by omega) (Int.mul_nonneg (by omega) (by omega))
        grind
      omega
    omega
  · have hqn : q ≤ -1 := by omega
    let p : Int := -q
    have hp1 : 1 ≤ p := by omega
    have hlin : 1024 - 64 * (Int.natAbs w : Int) ≤ (1024 + 64 * w) * p := by
      have hstep1 : 1024 - 64 * (Int.natAbs w : Int) ≤ 1024 + 64 * w := by omega
      have hstep2 : 0 ≤ (1024 + 64 * w) * (p - 1) := Int.mul_nonneg (by omega) (by omega)
      grind
    have hquad : (1024 + 64 * w) * p ≤ 1024 * (q * q) - 64 * (w * q) := by
      have hqp_eq : q * q = p * p := by grind
      have hwp_eq : -(w * q) = w * p := by grind
      have : 0 ≤ 1024 * (p * (p - 1)) := Int.mul_nonneg (by omega) (Int.mul_nonneg (by omega) (by omega))
      grind
    omega

/-! ### Group 1 (`U1.2` Part 1 — `B1`): `GL(4,2)`, `AGL(4,2)`, `AGL(4,2) ⋉ RM(1,4)`, & `D_16` Helpers -/

private theorem sumFinNat_congr : {n : Nat} → {f g : Fin n → Nat} →
    (∀ i, f i = g i) → sumFinNat f = sumFinNat g
  | 0, _, _, _ => rfl
  | _ + 1, _, _, h => by
      simp only [sumFinNat]
      rw [h 0, sumFinNat_congr (fun i => h i.succ)]

private theorem sumFinNat_const : {n : Nat} → (c : Nat) →
    sumFinNat (fun (_ : Fin n) => c) = n * c
  | 0, _ => by simp [sumFinNat]
  | n + 1, c => by
      simp only [sumFinNat, sumFinNat_const c]
      rw [Nat.add_mul, Nat.one_mul]; omega

private theorem sumFinNat_ite_const : {n : Nat} → (p : Fin n → Bool) → (c : Nat) →
    sumFinNat (fun i => if p i then c else 0) = boolWt p * c
  | 0, _, _ => by simp [sumFinNat, boolWt]
  | _ + 1, p, c => by
      simp only [sumFinNat, boolWt, sumFinNat_ite_const (fun i => p i.succ) c]
      rcases Bool.eq_false_or_eq_true (p 0) with hp | hp <;> simp [hp, Nat.add_mul]

private theorem boolWt_le_n : {n : Nat} → (p : Fin n → Bool) → boolWt p ≤ n
  | 0, _ => Nat.le_refl 0
  | _ + 1, p => by
      simp only [boolWt]
      have ih := boolWt_le_n (fun i => p i.succ)
      rcases Bool.eq_false_or_eq_true (p 0) with hp | hp <;> simp [hp] <;> omega

private theorem boolWt_not : {n : Nat} → (p : Fin n → Bool) →
    boolWt (fun i => !(p i)) = n - boolWt p
  | 0, _ => rfl
  | _ + 1, p => by
      simp only [boolWt]
      have ih := boolWt_not (fun i => p i.succ)
      have hle := boolWt_le_n (fun i => p i.succ)
      rw [ih]
      rcases Bool.eq_false_or_eq_true (p 0) with hp | hp <;> simp [hp] <;> omega

private theorem boolWt_or_disjoint : {n : Nat} → (p q : Fin n → Bool) →
    (∀ i, !(p i && q i) = true) →
    boolWt (fun i => p i || q i) = boolWt p + boolWt q
  | 0, _, _, _ => rfl
  | _ + 1, p, q, hd => by
      simp only [boolWt]
      have ih := boolWt_or_disjoint (fun i => p i.succ) (fun i => q i.succ) (fun i => hd i.succ)
      rw [ih]
      have h0 := hd 0
      rcases Bool.eq_false_or_eq_true (p 0) with hp | hp <;>
        rcases Bool.eq_false_or_eq_true (q 0) with hq | hq <;>
        simp [hp, hq] at h0 ⊢ <;> omega

private theorem boolWt_xor_mod2 : {n : Nat} → (p q : Fin n → Bool) →
    boolWt (fun i => xor (p i) (q i)) % 2 = (boolWt p + boolWt q) % 2
  | 0, _, _ => rfl
  | _ + 1, p, q => by
      simp only [boolWt]
      have ih := boolWt_xor_mod2 (fun i => p i.succ) (fun i => q i.succ)
      rcases Bool.eq_false_or_eq_true (p 0) with hp | hp <;>
        rcases Bool.eq_false_or_eq_true (q 0) with hq | hq <;>
        simp [hp, hq] <;> omega

private theorem boolWt_snoc : {n : Nat} → (f : Fin (n + 1) → Bool) →
    boolWt f = boolWt (fun i : Fin n => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) +
      (if f ⟨n, Nat.lt_succ_self n⟩ then 1 else 0)
  | 0, f => by simp [boolWt]
  | n + 1, f => by
      have ih := boolWt_snoc (fun i : Fin (n + 1) => f i.succ)
      change (if f 0 then 1 else 0) + boolWt (fun i : Fin (n + 1) => f i.succ) =
        ((if f ⟨0, Nat.lt_succ_of_lt (Nat.zero_lt_succ n)⟩ then 1 else 0) +
          boolWt (fun i : Fin n => f ⟨(Fin.succ i).val, Nat.lt_succ_of_lt (Fin.succ i).isLt⟩)) +
        (if f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩ then 1 else 0)
      rw [ih]
      have h0 : (⟨0, Nat.lt_succ_of_lt (Nat.zero_lt_succ n)⟩ : Fin (n + 2)) = 0 := rfl
      have htail : (fun i : Fin n => f (Fin.succ ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)) =
          (fun i : Fin n => f ⟨(Fin.succ i).val, Nat.lt_succ_of_lt (Fin.succ i).isLt⟩) := rfl
      have hlast : f (Fin.succ ⟨n, Nat.lt_succ_self n⟩) = f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩ := rfl
      rw [h0, htail, hlast]; omega

private theorem xor4_comm (a b : Fin 16) : xor4 a b = xor4 b a := by
  revert a b; decide

private theorem xor4_assoc (a b c : Fin 16) : xor4 (xor4 a b) c = xor4 a (xor4 b c) := by
  revert a b c; decide

private theorem xor4_self (a : Fin 16) : xor4 a a = 0 := by
  revert a; decide

private theorem xor4_zero_left (a : Fin 16) : xor4 0 a = a := by
  revert a; decide

private theorem xor4_zero_right (a : Fin 16) : xor4 a 0 = a := by
  revert a; decide

private theorem xor4_eq_zero_iff (a b : Fin 16) : xor4 a b = 0 ↔ a = b := by
  constructor
  · intro h
    calc a = xor4 a 0 := (xor4_zero_right a).symm
      _ = xor4 a (xor4 b b) := by rw [xor4_self]
      _ = xor4 (xor4 a b) b := (xor4_assoc a b b).symm
      _ = xor4 0 b := by rw [h]
      _ = b := xor4_zero_left b
  · intro h; subst h; exact xor4_self a

private theorem bit4_xor4 (a b : Fin 16) (j : Fin 4) :
    bit4 (xor4 a b) j = xor (bit4 a j) (bit4 b j) := by
  revert a b j; decide

private theorem fin16_eq_of_bit4 (a b : Fin 16) (h : ∀ j : Fin 4, bit4 a j = bit4 b j) :
    a = b := by
  have h0 := h 0; have h1 := h 1; have h2 := h 2; have h3 := h 3
  revert a b h0 h1 h2 h3; decide

private theorem inSpan1_xor4 (m0 x y : Fin 16) :
    inSpan1 m0 x = true → inSpan1 m0 y = true → inSpan1 m0 (xor4 x y) = true := by
  unfold inSpan1
  simp only [Bool.or_eq_true, beq_iff_eq]
  rintro (rfl | rfl) (rfl | rfl)
  · left; exact xor4_self _
  · right; exact xor4_zero_left _
  · right; exact xor4_zero_right _
  · left; exact xor4_self _

private theorem inSpan2_xor4 (m0 m1 x y : Fin 16) :
    inSpan2 m0 m1 x = true → inSpan2 m0 m1 y = true → inSpan2 m0 m1 (xor4 x y) = true := by
  unfold inSpan2
  simp only [Bool.or_eq_true]
  rintro (hx | hx) (hy | hy)
  · left; exact inSpan1_xor4 m0 x y hx hy
  · right
    have heq : xor4 (xor4 x y) m1 = xor4 x (xor4 y m1) := xor4_assoc x y m1
    rw [heq]; exact inSpan1_xor4 m0 x (xor4 y m1) hx hy
  · right
    have heq : xor4 (xor4 x y) m1 = xor4 (xor4 x m1) y := by
      rw [xor4_assoc, xor4_comm y m1, ← xor4_assoc]
    rw [heq]; exact inSpan1_xor4 m0 (xor4 x m1) y hx hy
  · left
    have heq : xor4 x y = xor4 (xor4 x m1) (xor4 y m1) := by
      rw [xor4_assoc, ← xor4_assoc m1 y m1, xor4_comm m1 y, xor4_assoc y m1 m1,
          xor4_self, xor4_zero_right]
    rw [heq]; exact inSpan1_xor4 m0 _ _ hx hy

private theorem boolWt_span_double (p : Fin 16 → Bool) (v : Fin 16)
    (hclosed : ∀ x y, p x = true → p y = true → p (xor4 x y) = true)
    (hv : p v = false) :
    boolWt (fun x => p x || p (xor4 x v)) = 2 * boolWt p := by
  have hdisj : ∀ x : Fin 16, !(p x && p (xor4 x v)) = true := by
    intro x
    cases hpx : p x
    · simp
    · cases hpxv : p (xor4 x v)
      · simp
      · exfalso
        have h1 := hclosed x (xor4 x v) hpx hpxv
        have heq : xor4 x (xor4 x v) = v := by
          rw [← xor4_assoc, xor4_self, xor4_zero_left]
        rw [heq, hv] at h1
        cases h1
  rw [boolWt_or_disjoint p (fun x => p (xor4 x v)) hdisj]
  have hshift : boolWt (fun x => p (xor4 x v)) = boolWt p :=
    boolWt_comp_bijective p (fun x => xor4 x v) (fun x => xor4 x v)
      (fun x => by rw [xor4_assoc, xor4_self, xor4_zero_right])
      (fun x => by rw [xor4_assoc, xor4_self, xor4_zero_right])
  rw [hshift]; omega

private theorem boolWt_inSpan1 (m0 : Fin 16) (hm0 : m0 ≠ ⟨0, by decide⟩) :
    boolWt (inSpan1 m0) = 2 := by
  revert m0 hm0; decide

private theorem boolWt_inSpan2 (m0 m1 : Fin 16) (hm0 : m0 ≠ ⟨0, by decide⟩)
    (hm1 : inSpan1 m0 m1 = false) :
    boolWt (inSpan2 m0 m1) = 4 := by
  unfold inSpan2
  rw [boolWt_span_double (inSpan1 m0) m1 (inSpan1_xor4 m0) hm1, boolWt_inSpan1 m0 hm0]

private theorem boolWt_inSpan3 (m0 m1 m2 : Fin 16) (hm0 : m0 ≠ ⟨0, by decide⟩)
    (hm1 : inSpan1 m0 m1 = false) (hm2 : inSpan2 m0 m1 m2 = false) :
    boolWt (inSpan3 m0 m1 m2) = 8 := by
  unfold inSpan3
  rw [boolWt_span_double (inSpan2 m0 m1) m2 (inSpan2_xor4 m0 m1) hm2, boolWt_inSpan2 m0 m1 hm0 hm1]

private theorem gl42Count_eq : gl42Count = 20160 := by
  unfold gl42Count
  have h3 : ∀ m0 m1 m2 : Fin 16,
      sumFinNat (fun m3 : Fin 16 => if isGL42B m0 m1 m2 m3 then 1 else 0) =
        if (!(m0 == ⟨0, by decide⟩) && !(inSpan1 m0 m1) && !(inSpan2 m0 m1 m2)) then 8 else 0 := by
    intro m0 m1 m2
    by_cases hpre : (!(m0 == ⟨0, by decide⟩) && !(inSpan1 m0 m1) && !(inSpan2 m0 m1 m2)) = true
    · simp only [hpre, ↓reduceIte]
      have hcongr : sumFinNat (fun m3 : Fin 16 => if isGL42B m0 m1 m2 m3 then 1 else 0) =
          sumFinNat (fun m3 : Fin 16 => if !(inSpan3 m0 m1 m2 m3) then 1 else 0) :=
        sumFinNat_congr (fun m3 => by unfold isGL42B; rw [hpre]; rfl)
      rw [hcongr, sumFinNat_ite_const, Nat.mul_one, boolWt_not]
      have hparts : m0 ≠ ⟨0, by decide⟩ ∧ inSpan1 m0 m1 = false ∧ inSpan2 m0 m1 m2 = false := by
        simp only [Bool.and_eq_true, Bool.not_eq_true', beq_eq_false_iff_ne] at hpre
        exact ⟨hpre.1.1, hpre.1.2, hpre.2⟩
      rw [boolWt_inSpan3 m0 m1 m2 hparts.1 hparts.2.1 hparts.2.2]
    · have hpf : (!(m0 == ⟨0, by decide⟩) && !(inSpan1 m0 m1) && !(inSpan2 m0 m1 m2)) = false := by
        cases h : (!(m0 == ⟨0, by decide⟩) && !(inSpan1 m0 m1) && !(inSpan2 m0 m1 m2)) <;>
          simp_all
      simp only [hpf, Bool.false_eq_true, ↓reduceIte]
      have hcongr : sumFinNat (fun m3 : Fin 16 => if isGL42B m0 m1 m2 m3 then 1 else 0) =
          sumFinNat (fun (_ : Fin 16) => 0) :=
        sumFinNat_congr (fun m3 => by unfold isGL42B; rw [hpf]; rfl)
      rw [hcongr, sumFinNat_const]
  have h2 : ∀ m0 m1 : Fin 16,
      sumFinNat (fun m2 : Fin 16 =>
        sumFinNat (fun m3 : Fin 16 => if isGL42B m0 m1 m2 m3 then 1 else 0)) =
        if (!(m0 == ⟨0, by decide⟩) && !(inSpan1 m0 m1)) then 96 else 0 := by
    intro m0 m1
    rw [sumFinNat_congr (fun m2 => h3 m0 m1 m2)]
    by_cases hpre : (!(m0 == ⟨0, by decide⟩) && !(inSpan1 m0 m1)) = true
    · simp only [hpre, Bool.true_and, ↓reduceIte]
      rw [sumFinNat_ite_const, boolWt_not]
      have hparts : m0 ≠ ⟨0, by decide⟩ ∧ inSpan1 m0 m1 = false := by
        simp only [Bool.and_eq_true, Bool.not_eq_true', beq_eq_false_iff_ne] at hpre
        exact hpre
      rw [boolWt_inSpan2 m0 m1 hparts.1 hparts.2]
    · have hpf : (!(m0 == ⟨0, by decide⟩) && !(inSpan1 m0 m1)) = false := by
        cases h : (!(m0 == ⟨0, by decide⟩) && !(inSpan1 m0 m1)) <;> simp_all
      simp only [hpf, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
      rw [sumFinNat_const]
  have h1 : ∀ m0 : Fin 16,
      sumFinNat (fun m1 : Fin 16 =>
        sumFinNat (fun m2 : Fin 16 =>
          sumFinNat (fun m3 : Fin 16 => if isGL42B m0 m1 m2 m3 then 1 else 0))) =
        if !(m0 == ⟨0, by decide⟩) then 1344 else 0 := by
    intro m0
    rw [sumFinNat_congr (fun m1 => h2 m0 m1)]
    by_cases hpre : (!(m0 == ⟨0, by decide⟩)) = true
    · simp only [hpre, Bool.true_and, ↓reduceIte]
      rw [sumFinNat_ite_const, boolWt_not]
      have hm0 : m0 ≠ ⟨0, by decide⟩ := by
        simp only [Bool.not_eq_true', beq_eq_false_iff_ne] at hpre; exact hpre
      rw [boolWt_inSpan1 m0 hm0]
    · have hpf : (!(m0 == ⟨0, by decide⟩)) = false := by
        cases h : (!(m0 == ⟨0, by decide⟩)) <;> simp_all
      simp only [hpf, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
      rw [sumFinNat_const]
  rw [sumFinNat_congr h1, sumFinNat_ite_const]
  have h15 : boolWt (fun m0 : Fin 16 => !(m0 == ⟨0, by decide⟩)) = 15 := by decide
  rw [h15]

private theorem matVecF2_eq_xor4 (M : Fin 4 → Fin 16) (i : Fin 16) :
    matVecF2 M i =
      xor4 (if bit4 i 0 then M 0 else 0)
        (xor4 (if bit4 i 1 then M 1 else 0)
          (xor4 (if bit4 i 2 then M 2 else 0)
            (if bit4 i 3 then M 3 else 0))) := by
  have haux : ∀ a b c d : Fin 16,
      (⟨(a.val ^^^ b.val ^^^ c.val ^^^ d.val) % 16, Nat.mod_lt _ (by decide)⟩ : Fin 16) =
        xor4 a (xor4 b (xor4 c d)) := by
    intro a b c d
    apply fin16_eq_of_bit4
    intro j
    rw [bit4_xor4, bit4_xor4, bit4_xor4]
    have ha := a.isLt; have hb := b.isLt; have hc := c.isLt; have hd := d.isLt
    have hbit : ∀ (x y : Nat) (hx : x < 16) (hy : y < 16),
        bit4 ⟨(x ^^^ y) % 16, Nat.mod_lt _ (by decide)⟩ j =
          xor (bit4 ⟨x, hx⟩ j) (bit4 ⟨y, hy⟩ j) :=
      fun x y hx hy => bit4_xor4 ⟨x, hx⟩ ⟨y, hy⟩ j
    have hlt_xor : ∀ x y : Nat, x < 16 → y < 16 → x ^^^ y < 16 := by
      intro x y hx hy
      have := (xor4 ⟨x, hx⟩ ⟨y, hy⟩).isLt
      have hx16 : (x ^^^ y) % 16 = x ^^^ y := by
        have h : ∀ u v : Fin 16, u.val ^^^ v.val < 16 := by decide
        exact Nat.mod_eq_of_lt (h ⟨x, hx⟩ ⟨y, hy⟩)
      omega
    have hab : a.val ^^^ b.val < 16 := hlt_xor _ _ ha hb
    have habc : a.val ^^^ b.val ^^^ c.val < 16 := hlt_xor _ _ hab hc
    rw [hbit _ _ habc hd]
    have heq1 : (⟨a.val ^^^ b.val ^^^ c.val, habc⟩ : Fin 16) =
        ⟨((a.val ^^^ b.val) ^^^ c.val) % 16, Nat.mod_lt _ (by decide)⟩ := by
      apply Fin.ext; exact (Nat.mod_eq_of_lt habc).symm
    rw [heq1, hbit _ _ hab hc]
    have heq2 : (⟨a.val ^^^ b.val, hab⟩ : Fin 16) =
        ⟨(a.val ^^^ b.val) % 16, Nat.mod_lt _ (by decide)⟩ := by
      apply Fin.ext; exact (Nat.mod_eq_of_lt hab).symm
    rw [heq2, hbit _ _ ha hb]
    cases bit4 a j <;> cases bit4 b j <;> cases bit4 c j <;> cases bit4 d j <;> rfl
  unfold matVecF2
  have h0 : (if bit4 i 0 then (M 0).val else 0) = (if bit4 i 0 then M 0 else (0 : Fin 16)).val := by
    cases bit4 i 0 <;> rfl
  have h1 : (if bit4 i 1 then (M 1).val else 0) = (if bit4 i 1 then M 1 else (0 : Fin 16)).val := by
    cases bit4 i 1 <;> rfl
  have h2 : (if bit4 i 2 then (M 2).val else 0) = (if bit4 i 2 then M 2 else (0 : Fin 16)).val := by
    cases bit4 i 2 <;> rfl
  have h3 : (if bit4 i 3 then (M 3).val else 0) = (if bit4 i 3 then M 3 else (0 : Fin 16)).val := by
    cases bit4 i 3 <;> rfl
  simp only [h0, h1, h2, h3]
  exact haux _ _ _ _

private theorem matVecF2_xor4 (M : Fin 4 → Fin 16) (x y : Fin 16) :
    matVecF2 M (xor4 x y) = xor4 (matVecF2 M x) (matVecF2 M y) := by
  have hbit : ∀ k : Fin 4,
      (if bit4 (xor4 x y) k then M k else 0) =
        xor4 (if bit4 x k then M k else 0)
             (if bit4 y k then M k else 0) := by
    intro k
    rw [bit4_xor4]
    cases bit4 x k <;> cases bit4 y k <;> simp [xor4_self, xor4_zero_left, xor4_zero_right]
  have hswap : ∀ a1 a2 b1 b2 : Fin 16,
      xor4 (xor4 a1 a2) (xor4 b1 b2) = xor4 (xor4 a1 b1) (xor4 a2 b2) := by
    intro a1 a2 b1 b2
    rw [xor4_assoc, ← xor4_assoc a2 b1 b2, xor4_comm a2 b1, xor4_assoc b1 a2 b2, ← xor4_assoc]
  have hswap4 : ∀ a0 a1 a2 a3 b0 b1 b2 b3 : Fin 16,
      xor4 (xor4 a0 b0) (xor4 (xor4 a1 b1) (xor4 (xor4 a2 b2) (xor4 a3 b3))) =
        xor4 (xor4 a0 (xor4 a1 (xor4 a2 a3))) (xor4 b0 (xor4 b1 (xor4 b2 b3))) := by
    intro a0 a1 a2 a3 b0 b1 b2 b3
    rw [hswap a2 b2 a3 b3, hswap a1 b1 (xor4 a2 a3) (xor4 b2 b3),
        hswap a0 b0 (xor4 a1 (xor4 a2 a3)) (xor4 b1 (xor4 b2 b3))]
  rw [matVecF2_eq_xor4, matVecF2_eq_xor4, matVecF2_eq_xor4]
  change xor4 (if bit4 (xor4 x y) 0 then M 0 else 0)
      (xor4 (if bit4 (xor4 x y) 1 then M 1 else 0)
        (xor4 (if bit4 (xor4 x y) 2 then M 2 else 0)
          (if bit4 (xor4 x y) 3 then M 3 else 0))) =
    xor4 (xor4 (if bit4 x 0 then M 0 else 0)
        (xor4 (if bit4 x 1 then M 1 else 0)
          (xor4 (if bit4 x 2 then M 2 else 0) (if bit4 x 3 then M 3 else 0))))
      (xor4 (if bit4 y 0 then M 0 else 0)
        (xor4 (if bit4 y 1 then M 1 else 0)
          (xor4 (if bit4 y 2 then M 2 else 0) (if bit4 y 3 then M 3 else 0))))
  rw [hbit 0, hbit 1, hbit 2, hbit 3]
  exact hswap4 _ _ _ _ _ _ _ _

private theorem matVecF2_basis (M : Fin 4 → Fin 16) :
    matVecF2 M 0 = 0 ∧
    matVecF2 M 1 = M 0 ∧
    matVecF2 M 2 = M 1 ∧
    matVecF2 M 4 = M 2 ∧
    matVecF2 M 8 = M 3 := by
  have hb0 : bit4 0 0 = false ∧ bit4 0 1 = false ∧
      bit4 0 2 = false ∧ bit4 0 3 = false := by decide
  have hb1 : bit4 1 0 = true ∧ bit4 1 1 = false ∧
      bit4 1 2 = false ∧ bit4 1 3 = false := by decide
  have hb2 : bit4 2 0 = false ∧ bit4 2 1 = true ∧
      bit4 2 2 = false ∧ bit4 2 3 = false := by decide
  have hb4 : bit4 4 0 = false ∧ bit4 4 1 = false ∧
      bit4 4 2 = true ∧ bit4 4 3 = false := by decide
  have hb8 : bit4 8 0 = false ∧ bit4 8 1 = false ∧
      bit4 8 2 = false ∧ bit4 8 3 = true := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
    (rw [matVecF2_eq_xor4];
     simp only [hb0, hb1, hb2, hb4, hb8, ↓reduceIte, Bool.false_eq_true,
       xor4_zero_left, xor4_zero_right])

private theorem nodup_length_le_of_subset {α : Type} [DecidableEq α] :
    ∀ {l1 l2 : List α}, l1.Nodup → (∀ x ∈ l1, x ∈ l2) → l1.length ≤ l2.length
  | [], _, _, _ => Nat.zero_le _
  | a :: xs, l2, hnd, hsub => by
      have ha_in : a ∈ l2 := hsub a (List.mem_cons_self)
      have ha_not : a ∉ xs := (List.nodup_cons.mp hnd).1
      have hxs_nd : xs.Nodup := (List.nodup_cons.mp hnd).2
      have hsub' : ∀ x ∈ xs, x ∈ l2.erase a := fun x hx =>
        have hne : x ≠ a := fun h => ha_not (h ▸ hx)
        (List.mem_erase_of_ne hne).mpr (hsub x (List.mem_cons_of_mem a hx))
      have ih := nodup_length_le_of_subset hxs_nd hsub'
      have hlen : (l2.erase a).length + 1 = l2.length := by
        have h1 := List.length_erase_of_mem ha_in
        have hpos : 0 < l2.length := List.length_pos_of_mem ha_in
        omega
      simp only [List.length_cons]; omega

private theorem fin_surj_of_inj {n : Nat} (f : Fin n → Fin n)
    (hinj : ∀ x y : Fin n, f x = f y → x = y) :
    ∀ y : Fin n, ∃ x : Fin n, f x = y := by
  intro y
  have hnd : ((List.finRange n).map f).Nodup :=
    nodup_map_of_inj f hinj (List.nodup_finRange n)
  have hmem : y ∈ (List.finRange n).map f := Classical.byContradiction fun hnot => by
    have hnd2 : (y :: (List.finRange n).map f).Nodup := List.nodup_cons.mpr ⟨hnot, hnd⟩
    have hsub : ∀ z ∈ (y :: (List.finRange n).map f), z ∈ List.finRange n := fun z _ =>
      List.mem_finRange z
    have hle := nodup_length_le_of_subset hnd2 hsub
    simp only [List.length_cons, List.length_map, List.length_finRange] at hle
    omega
  rcases List.mem_map.mp hmem with ⟨x, _, hfx⟩
  exact ⟨x, hfx⟩

private theorem isGL42_iff_bijective (M : Fin 4 → Fin 16) :
    isGL42 M ↔
      (∀ x y : Fin 16, matVecF2 M x = matVecF2 M y → x = y) ∧
      (∀ y : Fin 16, ∃ x : Fin 16, matVecF2 M x = y) := by
  have hker_iff : (∀ x y : Fin 16, matVecF2 M x = matVecF2 M y → x = y) ↔
      (∀ z : Fin 16, matVecF2 M z = 0 → z = 0) := by
    constructor
    · intro hinj z hz
      exact hinj z 0 (by rw [hz, (matVecF2_basis M).1])
    · intro hker x y hxy
      have hz : matVecF2 M (xor4 x y) = 0 := by
        rw [matVecF2_xor4, hxy, xor4_self]
      exact (xor4_eq_zero_iff x y).mp (hker _ hz)
  have hspan_mem : ∀ (z : Fin 16),
      (bit4 z 3 = false → bit4 z 2 = false → bit4 z 1 = false → inSpan1 (M 0) (matVecF2 M z) = true) ∧
      (bit4 z 3 = false → bit4 z 2 = false → inSpan2 (M 0) (M 1) (matVecF2 M z) = true) ∧
      (bit4 z 3 = false → inSpan3 (M 0) (M 1) (M 2) (matVecF2 M z) = true) := by
    intro z
    refine ⟨?_, ?_, ?_⟩
    · intro h3 h2 h1
      rw [matVecF2_eq_xor4, h1, h2, h3]
      simp only [Bool.false_eq_true, ↓reduceIte, xor4_zero_right]
      unfold inSpan1; cases bit4 z 0 <;> simp
    · intro h3 h2
      rw [matVecF2_eq_xor4, h2, h3]
      simp only [Bool.false_eq_true, ↓reduceIte, xor4_zero_right]
      unfold inSpan2 inSpan1
      cases bit4 z 0 <;> cases bit4 z 1 <;>
        simp [xor4_zero_left, xor4_zero_right, xor4_self, xor4_assoc]
    · intro h3
      rw [matVecF2_eq_xor4, h3]
      simp only [Bool.false_eq_true, ↓reduceIte, xor4_zero_right]
      unfold inSpan3 inSpan2 inSpan1
      cases bit4 z 0 <;> cases bit4 z 1 <;> cases bit4 z 2 <;>
        simp [xor4_zero_left, xor4_zero_right, xor4_self, xor4_assoc]
  constructor
  · intro hgl
    unfold isGL42 isGL42B at hgl
    simp only [Bool.and_eq_true, Bool.not_eq_true', beq_eq_false_iff_ne] at hgl
    have hm0 : M 0 ≠ 0 := hgl.1.1.1
    have hm1 : inSpan1 (M 0) (M 1) = false := hgl.1.1.2
    have hm2 : inSpan2 (M 0) (M 1) (M 2) = false := hgl.1.2
    have hm3 : inSpan3 (M 0) (M 1) (M 2) (M 3) = false := hgl.2
    have hinj : ∀ x y : Fin 16, matVecF2 M x = matVecF2 M y → x = y := hker_iff.mpr fun z hz => by
      have hz3 : bit4 z 3 = false := by
        cases h3 : bit4 z 3
        · rfl
        · exfalso
          let z' : Fin 16 := xor4 z 8
          have hz'3 : bit4 z' 3 = false := by rw [bit4_xor4, h3]; decide
          have hmem := (hspan_mem z').2.2 hz'3
          have heq : matVecF2 M z' = M 3 := by
            rw [matVecF2_xor4, hz, (matVecF2_basis M).2.2.2.2, xor4_zero_left]
          rw [heq, hm3] at hmem; cases hmem
      have hz2 : bit4 z 2 = false := by
        cases h2 : bit4 z 2
        · rfl
        · exfalso
          let z' : Fin 16 := xor4 z 4
          have hz'3 : bit4 z' 3 = false := by rw [bit4_xor4, hz3]; decide
          have hz'2 : bit4 z' 2 = false := by rw [bit4_xor4, h2]; decide
          have hmem := (hspan_mem z').2.1 hz'3 hz'2
          have heq : matVecF2 M z' = M 2 := by
            rw [matVecF2_xor4, hz, (matVecF2_basis M).2.2.2.1, xor4_zero_left]
          rw [heq, hm2] at hmem; cases hmem
      have hz1 : bit4 z 1 = false := by
        cases h1 : bit4 z 1
        · rfl
        · exfalso
          let z' : Fin 16 := xor4 z 2
          have hz'3 : bit4 z' 3 = false := by rw [bit4_xor4, hz3]; decide
          have hz'2 : bit4 z' 2 = false := by rw [bit4_xor4, hz2]; decide
          have hz'1 : bit4 z' 1 = false := by rw [bit4_xor4, h1]; decide
          have hmem := (hspan_mem z').1 hz'3 hz'2 hz'1
          have heq : matVecF2 M z' = M 1 := by
            rw [matVecF2_xor4, hz, (matVecF2_basis M).2.2.1, xor4_zero_left]
          rw [heq, hm1] at hmem; cases hmem
      have hz0 : bit4 z 0 = false := by
        cases h0 : bit4 z 0
        · rfl
        · exfalso
          have heq : z = 1 := by
            apply fin16_eq_of_bit4; intro j
            match j with
            | ⟨0, _⟩ => change bit4 z 0 = bit4 1 0; rw [h0]; decide
            | ⟨1, _⟩ => change bit4 z 1 = bit4 1 1; rw [hz1]; decide
            | ⟨2, _⟩ => change bit4 z 2 = bit4 1 2; rw [hz2]; decide
            | ⟨3, _⟩ => change bit4 z 3 = bit4 1 3; rw [hz3]; decide
          rw [heq, (matVecF2_basis M).2.1] at hz
          exact hm0 hz
      apply fin16_eq_of_bit4; intro j
      match j with
      | ⟨0, _⟩ => change bit4 z 0 = bit4 0 0; rw [hz0]; decide
      | ⟨1, _⟩ => change bit4 z 1 = bit4 0 1; rw [hz1]; decide
      | ⟨2, _⟩ => change bit4 z 2 = bit4 0 2; rw [hz2]; decide
      | ⟨3, _⟩ => change bit4 z 3 = bit4 0 3; rw [hz3]; decide
    exact ⟨hinj, fin_surj_of_inj (matVecF2 M) hinj⟩
  · rintro ⟨hinj, _⟩
    have hker := hker_iff.mp hinj
    unfold isGL42 isGL42B
    simp only [Bool.and_eq_true, Bool.not_eq_true', beq_eq_false_iff_ne]
    refine ⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩
    · intro hm0
      have h1 : matVecF2 M 1 = 0 := by rw [(matVecF2_basis M).2.1, hm0]; rfl
      have := hker _ h1; cases this
    · cases h1 : inSpan1 (M 0) (M 1)
      · rfl
      · exfalso; unfold inSpan1 at h1; simp only [Bool.or_eq_true, beq_iff_eq] at h1
        rcases h1 with hm1 | hm1
        · have hz : matVecF2 M 2 = 0 := by rw [(matVecF2_basis M).2.2.1, hm1]; rfl
          have := hker _ hz; cases this
        · have hz : matVecF2 M 3 = 0 := by
            have h3 : (3 : Fin 16) = xor4 1 2 := by decide
            rw [h3, matVecF2_xor4, (matVecF2_basis M).2.1, (matVecF2_basis M).2.2.1, hm1, xor4_self]
          have := hker _ hz; cases this
    · cases h2 : inSpan2 (M 0) (M 1) (M 2)
      · rfl
      · exfalso
        have hex : ∃ c0 c1 : Bool,
            M 2 = xor4 (if c0 then M 0 else 0) (if c1 then M 1 else 0) := by
          unfold inSpan2 inSpan1 at h2
          simp only [Bool.or_eq_true, beq_iff_eq] at h2
          rcases h2 with (h | h) | (h | h)
          · exact ⟨false, false, by change M 2 = xor4 0 0; rw [xor4_zero_left]; exact h⟩
          · exact ⟨true, false, by change M 2 = xor4 (M 0) 0; rw [xor4_zero_right]; exact h⟩
          · exact ⟨false, true, by
              change M 2 = xor4 0 (M 1); rw [xor4_zero_left]
              exact (xor4_eq_zero_iff _ _).mp h⟩
          · exact ⟨true, true, by
              change M 2 = xor4 (M 0) (M 1)
              have : xor4 (xor4 (M 2) (M 1)) (M 1) = xor4 (M 0) (M 1) := by rw [h]
              rw [xor4_assoc, xor4_self, xor4_zero_right] at this
              exact this⟩
        rcases hex with ⟨c0, c1, hm2⟩
        let z : Fin 16 := xor4 4
          (xor4 (if c0 then 1 else 0) (if c1 then 2 else 0))
        have hz : matVecF2 M z = 0 := by
          dsimp only [z]
          rw [matVecF2_xor4, matVecF2_xor4, (matVecF2_basis M).2.2.2.1, hm2]
          cases c0 <;> cases c1 <;>
            simp only [↓reduceIte, Bool.false_eq_true,
              (matVecF2_basis M).1, (matVecF2_basis M).2.1, (matVecF2_basis M).2.2.1,
              xor4_self, xor4_zero_left, xor4_zero_right]
        have hz0 := hker z hz
        have hbit2 : bit4 z 2 = true := by
          dsimp only [z]; cases c0 <;> cases c1 <;> decide
        rw [hz0] at hbit2; cases hbit2
    · cases h3 : inSpan3 (M 0) (M 1) (M 2) (M 3)
      · rfl
      · exfalso
        have hex : ∃ c0 c1 c2 : Bool,
            M 3 = xor4 (if c0 then M 0 else 0)
              (xor4 (if c1 then M 1 else 0) (if c2 then M 2 else 0)) := by
          unfold inSpan3 inSpan2 inSpan1 at h3
          simp only [Bool.or_eq_true, beq_iff_eq] at h3
          have hstep : ∀ x : Fin 16,
              ((x = 0 ∨ x = M 0) ∨ (xor4 x (M 1) = 0 ∨ xor4 x (M 1) = M 0)) →
              ∃ c0 c1 : Bool, x = xor4 (if c0 then M 0 else 0)
                (if c1 then M 1 else 0) := by
            rintro x ((h | h) | (h | h))
            · exact ⟨false, false, by change x = xor4 0 0; rw [xor4_zero_left]; exact h⟩
            · exact ⟨true, false, by change x = xor4 (M 0) 0; rw [xor4_zero_right]; exact h⟩
            · exact ⟨false, true, by
                change x = xor4 0 (M 1); rw [xor4_zero_left]
                exact (xor4_eq_zero_iff _ _).mp h⟩
            · exact ⟨true, true, by
                change x = xor4 (M 0) (M 1)
                have : xor4 (xor4 x (M 1)) (M 1) = xor4 (M 0) (M 1) := by rw [h]
                rw [xor4_assoc, xor4_self, xor4_zero_right] at this
                exact this⟩
          rcases h3 with hl | hr
          · obtain ⟨c0, c1, hx⟩ := hstep (M 3) hl
            exact ⟨c0, c1, false, by simp only [Bool.false_eq_true, ↓reduceIte, xor4_zero_right]; exact hx⟩
          · obtain ⟨c0, c1, hx⟩ := hstep (xor4 (M 3) (M 2)) hr
            refine ⟨c0, c1, true, ?_⟩
            have : xor4 (xor4 (M 3) (M 2)) (M 2) =
                xor4 (xor4 (if c0 then M 0 else 0) (if c1 then M 1 else 0)) (M 2) := by rw [hx]
            rw [xor4_assoc, xor4_self, xor4_zero_right, xor4_assoc] at this
            simpa only [↓reduceIte] using this
        rcases hex with ⟨c0, c1, c2, hm3⟩
        let z : Fin 16 := xor4 8
          (xor4 (if c0 then 1 else 0)
            (xor4 (if c1 then 2 else 0) (if c2 then 4 else 0)))
        have hz : matVecF2 M z = 0 := by
          dsimp only [z]
          rw [matVecF2_xor4, matVecF2_xor4, matVecF2_xor4, (matVecF2_basis M).2.2.2.2, hm3]
          cases c0 <;> cases c1 <;> cases c2 <;>
            simp only [↓reduceIte, Bool.false_eq_true,
              (matVecF2_basis M).1, (matVecF2_basis M).2.1, (matVecF2_basis M).2.2.1,
              (matVecF2_basis M).2.2.2.1, xor4_self, xor4_zero_left, xor4_zero_right]
        have hz0 := hker z hz
        have hbit3 : bit4 z 3 = true := by
          dsimp only [z]; cases c0 <;> cases c1 <;> cases c2 <;> decide
        rw [hz0] at hbit3; cases hbit3

private theorem bit4_aglPerm (M : Fin 4 → Fin 16) (t i : Fin 16) (j : Fin 4) :
    bit4 (aglPerm M t i) j =
      xor (bit4 t j)
        (xor (bit4 i 0 && bit4 (M 0) j)
          (xor (bit4 i 1 && bit4 (M 1) j)
            (xor (bit4 i 2 && bit4 (M 2) j) (bit4 i 3 && bit4 (M 3) j)))) := by
  unfold aglPerm
  rw [bit4_xor4, matVecF2_eq_xor4, bit4_xor4, bit4_xor4, bit4_xor4]
  have hbit0 : ∀ k : Fin 4, bit4 (if bit4 i k then M k else 0) j =
      (bit4 i k && bit4 (M k) j) := fun k => by
    cases bit4 i k
    · have hz : bit4 0 j = false := by revert j; decide
      simp [hz]
    · simp
  rw [hbit0 0, hbit0 1, hbit0 2, hbit0 3]
  cases bit4 t j <;>
    cases (bit4 i 0 && bit4 (M 0) j) <;>
    cases (bit4 i 1 && bit4 (M 1) j) <;>
    cases (bit4 i 2 && bit4 (M 2) j) <;>
    cases (bit4 i 3 && bit4 (M 3) j) <;> rfl

private theorem inRM14_comp_aglPerm (M : Fin 4 → Fin 16) (t : Fin 16) (c : Fin 16 → Bool)
    (hc : inRM14 c) : inRM14 (fun i => c (aglPerm M t i)) := by
  rcases hc with ⟨a, hca⟩
  let a' : Fin 5 → Bool := fun k =>
    match k with
    | ⟨0, _⟩ => rm14Codeword a t
    | ⟨1, _⟩ => xor (a 1 && bit4 (M 0) 0) (xor (a 2 && bit4 (M 0) 1)
                  (xor (a 3 && bit4 (M 0) 2) (a 4 && bit4 (M 0) 3)))
    | ⟨2, _⟩ => xor (a 1 && bit4 (M 1) 0) (xor (a 2 && bit4 (M 1) 1)
                  (xor (a 3 && bit4 (M 1) 2) (a 4 && bit4 (M 1) 3)))
    | ⟨3, _⟩ => xor (a 1 && bit4 (M 2) 0) (xor (a 2 && bit4 (M 2) 1)
                  (xor (a 3 && bit4 (M 2) 2) (a 4 && bit4 (M 2) 3)))
    | ⟨4, _⟩ => xor (a 1 && bit4 (M 3) 0) (xor (a 2 && bit4 (M 3) 1)
                  (xor (a 3 && bit4 (M 3) 2) (a 4 && bit4 (M 3) 3)))
  refine ⟨a', fun i => ?_⟩
  dsimp only
  rw [hca (aglPerm M t i)]
  unfold rm14Codeword
  rw [bit4_aglPerm M t i 0, bit4_aglPerm M t i 1, bit4_aglPerm M t i 2, bit4_aglPerm M t i 3]
  dsimp only [a']
  unfold rm14Codeword
  have hlin : ∀ (u w0 w1 w2 w3 w4 : Bool),
      (u && xor w0 (xor w1 (xor w2 (xor w3 w4)))) =
        xor (u && w0) (xor (u && w1) (xor (u && w2) (xor (u && w3) (u && w4)))) := by
    intro u w0 w1 w2 w3 w4
    cases u <;> simp
  have hlin4 : ∀ (w0 w1 w2 w3 u : Bool),
      (xor w0 (xor w1 (xor w2 w3)) && u) =
        xor (w0 && u) (xor (w1 && u) (xor (w2 && u) (w3 && u))) := by
    intro w0 w1 w2 w3 u; cases u <;> simp
  have hmul : ∀ (p q r : Bool), ((p && q) && r) = (p && (r && q)) := by
    intro p q r; cases p <;> cases q <;> cases r <;> rfl
  rw [hlin, hlin, hlin, hlin, hlin4, hlin4, hlin4, hlin4]
  simp only [hmul]
  -- Now both sides are pure XORs of the exact same 21 Boolean terms; group by bit4 i k
  have hgroup : ∀ (p0 p1 p2 p3 p4 q0 q1 q2 q3 q4 r0 r1 r2 r3 r4 s0 s1 s2 s3 s4 : Bool),
      xor (xor p0 (xor p1 (xor p2 (xor p3 p4))))
        (xor (xor q0 (xor q1 (xor q2 (xor q3 q4))))
          (xor (xor r0 (xor r1 (xor r2 (xor r3 r4))))
               (xor s0 (xor s1 (xor s2 (xor s3 s4)))))) =
      xor (xor p0 (xor q0 (xor r0 s0)))
        (xor (xor p1 (xor q1 (xor r1 s1)))
          (xor (xor p2 (xor q2 (xor r2 s2)))
            (xor (xor p3 (xor q3 (xor r3 s3)))
                 (xor p4 (xor q4 (xor r4 s4)))))) := by
    intro p0 p1 p2 p3 p4 q0 q1 q2 q3 q4 r0 r1 r2 r3 r4 s0 s1 s2 s3 s4
    -- Fold 4-way XOR transpose using 2-way swap twice
    have h2 : ∀ x0 x1 y0 y1 : Bool,
        xor (xor x0 x1) (xor y0 y1) = xor (xor x0 y0) (xor x1 y1) := by
      intro x0 x1 y0 y1; cases x0 <;> cases x1 <;> cases y0 <;> cases y1 <;> rfl
    have h5 : ∀ a0 a1 a2 a3 a4 b0 b1 b2 b3 b4 : Bool,
        xor (xor a0 (xor a1 (xor a2 (xor a3 a4)))) (xor b0 (xor b1 (xor b2 (xor b3 b4)))) =
        xor (xor a0 b0) (xor (xor a1 b1) (xor (xor a2 b2) (xor (xor a3 b3) (xor a4 b4)))) := by
      intro a0 a1 a2 a3 a4 b0 b1 b2 b3 b4
      rw [h2 a0 _ b0 _, h2 a1 _ b1 _, h2 a2 _ b2 _, h2 a3 a4 b3 b4]
    rw [h5 r0 r1 r2 r3 r4 s0 s1 s2 s3 s4,
        h5 q0 q1 q2 q3 q4 (xor r0 s0) (xor r1 s1) (xor r2 s2) (xor r3 s3) (xor r4 s4),
        h5 p0 p1 p2 p3 p4 (xor q0 (xor r0 s0)) (xor q1 (xor r1 s1))
          (xor q2 (xor r2 s2)) (xor q3 (xor r3 s3)) (xor q4 (xor r4 s4))]
  rw [hgroup]
  simp only [Bool.xor_assoc]

private theorem bw16BoxReflect_bits (n : Nat) (hn : n ≤ 7) :
    ((7 - n) % 2 == 1) = !(n % 2 == 1) ∧
    (((7 - n) / 2) % 2 == 1) = !((n / 2) % 2 == 1) := by
  have hcases : n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 ∨ n = 4 ∨ n = 5 ∨ n = 6 ∨ n = 7 := by omega
  rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide

private theorem inRM14_xor (c1 c2 : Fin 16 → Bool) (h1 : inRM14 c1) (h2 : inRM14 c2) :
    inRM14 (fun i => xor (c1 i) (c2 i)) := by
  rcases h1 with ⟨a1, ha1⟩
  rcases h2 with ⟨a2, ha2⟩
  refine ⟨fun k => xor (a1 k) (a2 k), fun i => ?_⟩
  dsimp only
  rw [ha1 i, ha2 i]
  unfold rm14Codeword
  have h2 : ∀ x0 x1 y0 y1 : Bool,
      xor (xor x0 x1) (xor y0 y1) = xor (xor x0 y0) (xor x1 y1) := by
    intro x0 x1 y0 y1; cases x0 <;> cases x1 <;> cases y0 <;> cases y1 <;> rfl
  have h5 : ∀ a0 a1 a2 a3 a4 b0 b1 b2 b3 b4 : Bool,
      xor (xor a0 (xor a1 (xor a2 (xor a3 a4)))) (xor b0 (xor b1 (xor b2 (xor b3 b4)))) =
      xor (xor a0 b0) (xor (xor a1 b1) (xor (xor a2 b2) (xor (xor a3 b3) (xor a4 b4)))) := by
    intro a0 a1 a2 a3 a4 b0 b1 b2 b3 b4
    rw [h2 a0 _ b0 _, h2 a1 _ b1 _, h2 a2 _ b2 _, h2 a3 a4 b3 b4]
  have hand : ∀ x y b : Bool, xor (x && b) (y && b) = (xor x y && b) := by
    intro x y b; cases x <;> cases y <;> cases b <;> rfl
  rw [h5, hand, hand, hand, hand]

theorem thm_u1_2_bw16_finite_box_and_truncation :
    gl42Count = 20160 ∧
    agl42Count = 322560 ∧
    affineBW16BoxCount = 10321920 ∧
    (∀ M : Fin 4 → Fin 16,
      isGL42 M ↔
        (∀ x y : Fin 16, matVecF2 M x = matVecF2 M y → x = y) ∧
        (∀ y : Fin 16, ∃ x : Fin 16, matVecF2 M x = y)) ∧
    (∀ (M : Fin 4 → Fin 16) (t : Fin 16), isGL42 M →
      (∀ x y : Fin 16, aglPerm M t x = aglPerm M t y → x = y) ∧
      (∀ y : Fin 16, ∃ x : Fin 16, aglPerm M t x = y) ∧
      (∀ c : Fin 16 → Bool, inRM14 c → inRM14 (fun i => c (aglPerm M t i))) ∧
      (∀ b : Fin 16 → Bool, inD16Bin b → inD16Bin (fun i => b (aglPerm M t i))) ∧
      (∀ x : Fin 16 → Nat, inBW16Nat x → inBW16Nat (fun i => x (aglPerm M t i))) ∧
      (∀ x : Fin 16 → Nat, (∀ i, x i ≤ 7) → ∀ i, x (aglPerm M t i) ≤ 7) ∧
      (∀ i : Fin 16, (fun _ : Fin 16 => (0 : Nat)) (aglPerm M t i) = 0)) ∧
    (∀ M1 t1 M2 t2, (∀ i : Fin 16, aglPerm M1 t1 i = aglPerm M2 t2 i) → M1 = M2 ∧ t1 = t2) ∧
    (∀ c : Fin 16 → Bool, inRM14 c →
      (∀ x : Fin 16 → Nat, (∀ i, x i ≤ 7) →
        (∀ i, bw16BoxReflect c x i ≤ 7) ∧
        (inBW16Nat x → inBW16Nat (bw16BoxReflect c x)) ∧
        (∀ i, bw16BoxReflect c (bw16BoxReflect c x) i = x i)) ∧
      ((∃ i : Fin 16, c i = true) → ∃ i : Fin 16, bw16BoxReflect c (fun _ => 0) i ≠ 0) ∧
      (∀ (M : Fin 4 → Fin 16) (t : Fin 16) (x : Fin 16 → Nat) (i : Fin 16),
        bw16BoxReflect c x (aglPerm M t i) =
          bw16BoxReflect (fun j => c (aglPerm M t j)) (fun j => x (aglPerm M t j)) i)) ∧
    (∀ M1 t1 a1 M2 t2 a2, isGL42 M1 → isGL42 M2 →
      (∀ x : Fin 16 → Nat, (∀ i, x i ≤ 7) →
        ∀ i, bw16BoxAffineAct M1 t1 (rm14Codeword a1) x i =
             bw16BoxAffineAct M2 t2 (rm14Codeword a2) x i) →
      M1 = M2 ∧ t1 = t2 ∧ a1 = a2) ∧
    (∀ a : Fin 5 → Bool, inD16Bin (rm14Codeword a)) ∧
    (∀ a b : Fin 5 → Bool, (∀ i : Fin 16, rm14Codeword a i = rm14Codeword b i) → a = b) ∧
    (∀ a : Fin 5 → Bool, inRM14 (fun i => !(rm14Codeword a i))) ∧
    ((∀ u : Fin 15 → Bool, inD16Bin (d16Encode u) ∧ ∀ i : Fin 15, d16Decode (d16Encode u) i = u i) ∧
      (∀ b : Fin 16 → Bool, inD16Bin b → ∀ i : Fin 16, d16Encode (d16Decode b) i = b i)) ∧
    (∀ c0 b1 b2 b3 : Fin 16 → Bool, inRM14 c0 → inD16Bin b1 →
      (inBW16Nat (r4Word c0 b1 b2 b3) ∧
        (inBW16Nat (fun i => r4Word c0 b1 b2 b3 i / 2) ↔ (inRM14 b1 ∧ inD16Bin b2)))) ∧
    ((((2 ^ 5 : Nat) : Rat) / ((2 ^ 15 : Nat) : Rat) *
        (((2 ^ 15 : Nat) : Rat) / ((2 ^ 16 : Nat) : Rat)) = (1 : Rat) / (2048 : Rat)) ∧
      (1 : Rat) / (2048 : Rat) = rpow (1 / 2) 11) := by
  have hagl_cnt : agl42Count = 322560 := by
    unfold agl42Count; rw [sumFinNat_const, gl42Count_eq]
  have haff_cnt : affineBW16BoxCount = 10321920 := by
    unfold affineBW16BoxCount; rw [sumFinNat_const, hagl_cnt]
  have hrm14_d16 : ∀ a : Fin 5 → Bool, inD16Bin (rm14Codeword a) := by
    intro a
    unfold inD16Bin
    have hfun : rm14Codeword a = rm14Codeword (fun k =>
      match k with
      | ⟨0, _⟩ => a 0
      | ⟨1, _⟩ => a 1
      | ⟨2, _⟩ => a 2
      | ⟨3, _⟩ => a 3
      | ⟨4, _⟩ => a 4) := by
      funext i; unfold rm14Codeword; rfl
    rw [hfun]
    exact rm14_even_aux (a 0) (a 1) (a 2) (a 3) (a 4)
  have hrm14_inj : ∀ a b : Fin 5 → Bool,
      (∀ i : Fin 16, rm14Codeword a i = rm14Codeword b i) → a = b := by
    intro a b hab
    have ha := rm14_eval_basis a
    have hb := rm14_eval_basis b
    have h0 : a 0 = b 0 := by rw [← ha.1, ← hb.1, hab ⟨0, by decide⟩]
    have h1 : a 1 = b 1 := by
      have h := hab ⟨1, by decide⟩
      rw [ha.2.1, hb.2.1, h0] at h
      revert h; cases b 0 <;> cases a 1 <;> cases b 1 <;> decide
    have h2 : a 2 = b 2 := by
      have h := hab ⟨2, by decide⟩
      rw [ha.2.2.1, hb.2.2.1, h0] at h
      revert h; cases b 0 <;> cases a 2 <;> cases b 2 <;> decide
    have h3 : a 3 = b 3 := by
      have h := hab ⟨4, by decide⟩
      rw [ha.2.2.2.1, hb.2.2.2.1, h0] at h
      revert h; cases b 0 <;> cases a 3 <;> cases b 3 <;> decide
    have h4 : a 4 = b 4 := by
      have h := hab ⟨8, by decide⟩
      rw [ha.2.2.2.2, hb.2.2.2.2, h0] at h
      revert h; cases b 0 <;> cases a 4 <;> cases b 4 <;> decide
    funext k
    match k with
    | ⟨0, _⟩ => exact h0
    | ⟨1, _⟩ => exact h1
    | ⟨2, _⟩ => exact h2
    | ⟨3, _⟩ => exact h3
    | ⟨4, _⟩ => exact h4
  have hagl_faith : ∀ M1 t1 M2 t2,
      (∀ i : Fin 16, aglPerm M1 t1 i = aglPerm M2 t2 i) → M1 = M2 ∧ t1 = t2 := by
    intro M1 t1 M2 t2 h
    have ht : t1 = t2 := by
      have h0 := h 0
      unfold aglPerm at h0
      rw [(matVecF2_basis M1).1, (matVecF2_basis M2).1, xor4_zero_left, xor4_zero_left] at h0
      exact h0
    subst ht
    refine ⟨?_, rfl⟩
    have hlin : ∀ i : Fin 16, matVecF2 M1 i = matVecF2 M2 i := fun i => by
      have hi := h i; unfold aglPerm at hi
      have h2 := congrArg (fun u => xor4 u t1) hi
      rw [xor4_assoc, xor4_self, xor4_zero_right, xor4_assoc, xor4_self, xor4_zero_right] at h2
      exact h2
    funext k
    match k with
    | ⟨0, _⟩ => have := hlin 1; rw [(matVecF2_basis M1).2.1, (matVecF2_basis M2).2.1] at this; exact this
    | ⟨1, _⟩ => have := hlin 2; rw [(matVecF2_basis M1).2.2.1, (matVecF2_basis M2).2.2.1] at this; exact this
    | ⟨2, _⟩ => have := hlin 4; rw [(matVecF2_basis M1).2.2.2.1, (matVecF2_basis M2).2.2.2.1] at this; exact this
    | ⟨3, _⟩ => have := hlin 8; rw [(matVecF2_basis M1).2.2.2.2, (matVecF2_basis M2).2.2.2.2] at this; exact this
  refine ⟨gl42Count_eq, hagl_cnt, haff_cnt, isGL42_iff_bijective, ?_, hagl_faith, ?_, ?_,
    hrm14_d16, hrm14_inj, ?_, ?_, ?_, ?_⟩
  · intro M t hgl
    obtain ⟨hMinj, hMsurj⟩ := (isGL42_iff_bijective M).mp hgl
    have hinj : ∀ x y : Fin 16, aglPerm M t x = aglPerm M t y → x = y := by
      intro x y hxy; unfold aglPerm at hxy
      have h2 := congrArg (fun u => xor4 u t) hxy
      rw [xor4_assoc, xor4_self, xor4_zero_right, xor4_assoc, xor4_self, xor4_zero_right] at h2
      exact hMinj x y h2
    have hsurj : ∀ y : Fin 16, ∃ x : Fin 16, aglPerm M t x = y :=
      fin_surj_of_inj (aglPerm M t) hinj
    let inv : Fin 16 → Fin 16 := fun y => Classical.choose (hsurj y)
    have hright : ∀ y : Fin 16, aglPerm M t (inv y) = y := fun y => Classical.choose_spec (hsurj y)
    have hleft : ∀ x : Fin 16, inv (aglPerm M t x) = x := fun x => hinj _ _ (hright _)
    have hd16 : ∀ b : Fin 16 → Bool, inD16Bin b → inD16Bin (fun i => b (aglPerm M t i)) := by
      intro b hb; unfold inD16Bin at hb ⊢
      rw [boolWt_comp_bijective b (aglPerm M t) inv hleft hright]; exact hb
    refine ⟨hinj, hsurj, inRM14_comp_aglPerm M t, hd16, ?_, fun x hx i => hx (aglPerm M t i),
      fun _ => rfl⟩
    intro x hx
    exact ⟨inRM14_comp_aglPerm M t (fun i => x i % 2 == 1) hx.1,
           hd16 (fun i => (x i / 2) % 2 == 1) hx.2⟩
  · intro c hc
    have hcd16 : inD16Bin c := by
      rcases hc with ⟨a, ha⟩
      have heq : c = rm14Codeword a := funext ha
      rw [heq]; exact hrm14_d16 a
    refine ⟨?_, ?_, fun _ _ _ _ => rfl⟩
    · intro x hx
      refine ⟨fun i => by unfold bw16BoxReflect; cases c i <;> simp <;> have := hx i <;> omega,
              ?_,
              fun i => by unfold bw16BoxReflect; cases c i <;> simp <;> have := hx i <;> omega⟩
      intro hbw
      have hlsb : (fun i => bw16BoxReflect c x i % 2 == 1) =
          (fun i => xor (x i % 2 == 1) (c i)) := by
        funext i; unfold bw16BoxReflect
        cases c i
        · simp
        · simp only [↓reduceIte, Bool.xor_true]
          exact (bw16BoxReflect_bits (x i) (hx i)).1
      have hbit1 : (fun i => (bw16BoxReflect c x i / 2) % 2 == 1) =
          (fun i => xor ((x i / 2) % 2 == 1) (c i)) := by
        funext i; unfold bw16BoxReflect
        cases c i
        · simp
        · simp only [↓reduceIte, Bool.xor_true]
          exact (bw16BoxReflect_bits (x i) (hx i)).2
      refine ⟨?_, ?_⟩
      · rw [hlsb]; exact inRM14_xor _ c hbw.1 hc
      · rw [hbit1]; unfold inD16Bin
        rw [boolWt_xor_mod2]
        have h1 : boolWt (fun i => (x i / 2) % 2 == 1) % 2 = 0 := hbw.2
        have h2 : boolWt c % 2 = 0 := hcd16
        omega
    · rintro ⟨i, hci⟩
      refine ⟨i, ?_⟩
      unfold bw16BoxReflect; simp [hci]
  · intro M1 t1 a1 M2 t2 a2 _hgl1 _hgl2 hact
    have h0 := hact (fun _ => 0) (fun _ => Nat.zero_le 7)
    have ha : a1 = a2 := by
      apply hrm14_inj; intro i
      have hi := h0 i
      unfold bw16BoxAffineAct bw16BoxReflect at hi
      cases h1 : rm14Codeword a1 i <;> cases h2 : rm14Codeword a2 i <;> simp [h1, h2] at hi ⊢
    subst ha
    have hperm : ∀ i : Fin 16, aglPerm M1 t1 i = aglPerm M2 t2 i := by
      intro i
      let k := aglPerm M1 t1 i
      let ek : Fin 16 → Nat := fun j => if j == k then 1 else 0
      have hek : ∀ j : Fin 16, ek j ≤ 7 := fun j => by dsimp only [ek]; split <;> omega
      have hi := hact ek hek i
      unfold bw16BoxAffineAct bw16BoxReflect at hi
      have hsame : ek (aglPerm M1 t1 i) = ek (aglPerm M2 t2 i) := by
        cases hci : rm14Codeword a1 i
        · simpa [hci] using hi
        · simp only [hci, ↓reduceIte] at hi
          have h1 := hek (aglPerm M1 t1 i)
          have h2 := hek (aglPerm M2 t2 i)
          omega
      dsimp only [ek, k] at hsame
      simp only [beq_self_eq_true, ↓reduceIte] at hsame
      cases hbeq : (aglPerm M2 t2 i == aglPerm M1 t1 i)
      · simp [hbeq] at hsame
      · exact (beq_iff_eq.mp hbeq).symm
    obtain ⟨hM, ht⟩ := hagl_faith M1 t1 M2 t2 hperm
    exact ⟨hM, ht, rfl⟩
  · intro a
    refine ⟨fun k => if k = 0 then !(a 0) else a k, ?_⟩
    intro i
    unfold rm14Codeword
    have hne1 : (1 : Fin 5) ≠ 0 := by decide
    have hne2 : (2 : Fin 5) ≠ 0 := by decide
    have hne3 : (3 : Fin 5) ≠ 0 := by decide
    have hne4 : (4 : Fin 5) ≠ 0 := by decide
    simp only [↓reduceIte, hne1, hne2, hne3, hne4]
    cases a 0 <;> cases (xor (a 1 && bit4 i 0) (xor (a 2 && bit4 i 1)
      (xor (a 3 && bit4 i 2) (a 4 && bit4 i 3)))) <;> rfl
  · refine ⟨?_, ?_⟩
    · intro u
      refine ⟨?_, fun i => by unfold d16Decode d16Encode; simp [i.isLt]⟩
      unfold inD16Bin
      rw [boolWt_snoc (d16Encode u)]
      have hhead : (fun i : Fin 15 => d16Encode u ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) = u := by
        funext i; unfold d16Encode; simp [i.isLt]
      have hlast : d16Encode u ⟨15, by decide⟩ = (boolWt u % 2 == 1) := by
        unfold d16Encode; simp
      rw [hhead, hlast]
      cases hpar : (boolWt u % 2 == 1)
      · have : boolWt u % 2 ≠ 1 := by simpa using hpar
        simp; omega
      · have : boolWt u % 2 = 1 := by simpa using hpar
        simp; omega
    · intro b hb i
      unfold d16Encode d16Decode
      by_cases hi : i.val < 15
      · simp [hi]
      · have hi15 : i = ⟨15, by decide⟩ := Fin.ext (show i.val = 15 by have := i.isLt; omega)
        subst hi15
        simp only [Nat.lt_irrefl, ↓reduceDIte]
        have hsnoc := boolWt_snoc b
        have hev : boolWt b % 2 = 0 := hb
        cases hlast : b ⟨15, by decide⟩
        · simp only [hlast, Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at hsnoc
          have h0 : boolWt (fun i : Fin 15 => b ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) % 2 = 0 := by omega
          simpa using h0
        · simp only [hlast, ↓reduceIte] at hsnoc
          have h1 : boolWt (fun i : Fin 15 => b ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) % 2 = 1 := by omega
          simpa using h1
  · intro c0 b1 b2 b3 hc0 hb1
    have hf0 : (fun i => r4Word c0 b1 b2 b3 i % 2 == 1) = c0 := by
      funext i; exact (r4Word_bits (c0 i) (b1 i) (b2 i) (b3 i)).1
    have hf1 : (fun i => (r4Word c0 b1 b2 b3 i / 2) % 2 == 1) = b1 := by
      funext i; exact (r4Word_bits (c0 i) (b1 i) (b2 i) (b3 i)).2.1
    have hf2 : (fun i => ((r4Word c0 b1 b2 b3 i / 2) / 2) % 2 == 1) = b2 := by
      funext i; exact (r4Word_bits (c0 i) (b1 i) (b2 i) (b3 i)).2.2
    refine ⟨⟨by rw [hf0]; exact hc0, by rw [hf1]; exact hb1⟩, ?_⟩
    unfold inBW16Nat
    rw [hf1, hf2]
  · refine ⟨by grind, ?_⟩
    simp only [rpow]; grind

private theorem phi8T_phi8_eq (q : Fin 8 → Int) (r : Fin 8) : phi8T (phi8 q) r = 2 * q r := by
  have hT := phi8T_eval (phi8 q)
  have hP := phi8_eval q
  match r with
  | ⟨0, _⟩ => rw [hT.1, hP.1, hP.2.1]; omega
  | ⟨1, _⟩ => rw [hT.2.1, hP.1, hP.2.1]; omega
  | ⟨2, _⟩ => rw [hT.2.2.1, hP.2.2.1, hP.2.2.2.1]; omega
  | ⟨3, _⟩ => rw [hT.2.2.2.1, hP.2.2.1, hP.2.2.2.1]; omega
  | ⟨4, _⟩ => rw [hT.2.2.2.2.1, hP.2.2.2.2.1, hP.2.2.2.2.2.1]; omega
  | ⟨5, _⟩ => rw [hT.2.2.2.2.2.1, hP.2.2.2.2.1, hP.2.2.2.2.2.1]; omega
  | ⟨6, _⟩ => rw [hT.2.2.2.2.2.2.1, hP.2.2.2.2.2.2.1, hP.2.2.2.2.2.2.2]; omega
  | ⟨7, _⟩ => rw [hT.2.2.2.2.2.2.2, hP.2.2.2.2.2.2.1, hP.2.2.2.2.2.2.2]; omega

private theorem normSqInt_phi8T (v : Fin 8 → Int) : normSqInt (phi8T v) = 2 * normSqInt v := by
  have hT := phi8T_eval v
  rw [normSqInt8_unfold, normSqInt8_unfold, hT.1, hT.2.1, hT.2.2.1, hT.2.2.2.1,
    hT.2.2.2.2.1, hT.2.2.2.2.2.1, hT.2.2.2.2.2.2.1, hT.2.2.2.2.2.2.2]
  grind

private theorem even_diff_plus_sum (a b : Int) : ((a - b) + (a + b)) % 2 = 0 := by omega

private theorem even_sum4_of_sum8 (q0 q1 q2 q3 q4 q5 q6 q7 : Int)
    (h : (q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7) % 2 = 0) :
    ((q0 + q1) + (q2 + q3) + (q4 + q5) + (q6 + q7)) % 2 = 0 := by omega

private theorem even_pair_sum_half (a b : Int) (h : (a + b) % 2 = 0) :
    (a + b) / 2 + (b - a) / 2 = b := by omega

private theorem even_pair_diff_half (a b : Int) (h : (a + b) % 2 = 0) :
    (a + b) / 2 - (b - a) / 2 = a := by omega

private theorem phi8D8_kernel (v : Fin 8 → Int) :
    inPhi8D8 v ↔ phi8D8CosetBits v = (fun _ => false, false) := by
  constructor
  · rintro ⟨q, hq, hv⟩
    unfold phi8D8CosetBits
    have hsum : sumInt q % 2 = 0 := hq
    rw [sumInt8_unfold] at hsum
    have hP := phi8_eval q
    have h0 : v ⟨0, by decide⟩ = q ⟨0, by decide⟩ - q ⟨1, by decide⟩ := by
      have := hv ⟨0, by decide⟩; rw [hP.1] at this; exact this
    have h1 : v ⟨1, by decide⟩ = q ⟨0, by decide⟩ + q ⟨1, by decide⟩ := by
      have := hv ⟨1, by decide⟩; rw [hP.2.1] at this; exact this
    have h2 : v ⟨2, by decide⟩ = q ⟨2, by decide⟩ - q ⟨3, by decide⟩ := by
      have := hv ⟨2, by decide⟩; rw [hP.2.2.1] at this; exact this
    have h3 : v ⟨3, by decide⟩ = q ⟨2, by decide⟩ + q ⟨3, by decide⟩ := by
      have := hv ⟨3, by decide⟩; rw [hP.2.2.2.1] at this; exact this
    have h4 : v ⟨4, by decide⟩ = q ⟨4, by decide⟩ - q ⟨5, by decide⟩ := by
      have := hv ⟨4, by decide⟩; rw [hP.2.2.2.2.1] at this; exact this
    have h5 : v ⟨5, by decide⟩ = q ⟨4, by decide⟩ + q ⟨5, by decide⟩ := by
      have := hv ⟨5, by decide⟩; rw [hP.2.2.2.2.2.1] at this; exact this
    have h6 : v ⟨6, by decide⟩ = q ⟨6, by decide⟩ - q ⟨7, by decide⟩ := by
      have := hv ⟨6, by decide⟩; rw [hP.2.2.2.2.2.2.1] at this; exact this
    have h7 : v ⟨7, by decide⟩ = q ⟨6, by decide⟩ + q ⟨7, by decide⟩ := by
      have := hv ⟨7, by decide⟩; rw [hP.2.2.2.2.2.2.2] at this; exact this
    apply Prod.ext
    · funext j
      match j with
      | ⟨0, _⟩ =>
          have hev : (v ⟨0, by decide⟩ + v ⟨1, by decide⟩) % 2 = 0 := by
            rw [h0, h1]; exact even_diff_plus_sum _ _
          change ((v ⟨0, by decide⟩ + v ⟨1, by decide⟩) % 2 != 0) = false
          rw [hev]; rfl
      | ⟨1, _⟩ =>
          have hev : (v ⟨2, by decide⟩ + v ⟨3, by decide⟩) % 2 = 0 := by
            rw [h2, h3]; exact even_diff_plus_sum _ _
          change ((v ⟨2, by decide⟩ + v ⟨3, by decide⟩) % 2 != 0) = false
          rw [hev]; rfl
      | ⟨2, _⟩ =>
          have hev : (v ⟨4, by decide⟩ + v ⟨5, by decide⟩) % 2 = 0 := by
            rw [h4, h5]; exact even_diff_plus_sum _ _
          change ((v ⟨4, by decide⟩ + v ⟨5, by decide⟩) % 2 != 0) = false
          rw [hev]; rfl
      | ⟨3, _⟩ =>
          have hev : (v ⟨6, by decide⟩ + v ⟨7, by decide⟩) % 2 = 0 := by
            rw [h6, h7]; exact even_diff_plus_sum _ _
          change ((v ⟨6, by decide⟩ + v ⟨7, by decide⟩) % 2 != 0) = false
          rw [hev]; rfl
    · have hev : (v ⟨1, by decide⟩ + v ⟨3, by decide⟩ + v ⟨5, by decide⟩ + v ⟨7, by decide⟩) % 2 = 0 := by
        rw [h1, h3, h5, h7]; exact even_sum4_of_sum8 _ _ _ _ _ _ _ _ hsum
      rw [hev]; rfl
  · intro hbits
    unfold phi8D8CosetBits at hbits
    have hpp : ∀ j : Fin 4,
        ((v ⟨2 * j.val, by omega⟩ + v ⟨2 * j.val + 1, by omega⟩) % 2 != 0) = false := fun j =>
      congrFun (congrArg Prod.fst hbits) j
    have hp : ((v ⟨1, by decide⟩ + v ⟨3, by decide⟩ + v ⟨5, by decide⟩ + v ⟨7, by decide⟩) % 2 != 0) = false :=
      congrArg Prod.snd hbits
    have hev0 : (v ⟨0, by decide⟩ + v ⟨1, by decide⟩) % 2 = 0 :=
      bne_eq_false_iff_eq.mp (hpp ⟨0, by decide⟩)
    have hev1 : (v ⟨2, by decide⟩ + v ⟨3, by decide⟩) % 2 = 0 :=
      bne_eq_false_iff_eq.mp (hpp ⟨1, by decide⟩)
    have hev2 : (v ⟨4, by decide⟩ + v ⟨5, by decide⟩) % 2 = 0 :=
      bne_eq_false_iff_eq.mp (hpp ⟨2, by decide⟩)
    have hev3 : (v ⟨6, by decide⟩ + v ⟨7, by decide⟩) % 2 = 0 :=
      bne_eq_false_iff_eq.mp (hpp ⟨3, by decide⟩)
    have hevp : (v ⟨1, by decide⟩ + v ⟨3, by decide⟩ + v ⟨5, by decide⟩ + v ⟨7, by decide⟩) % 2 = 0 :=
      bne_eq_false_iff_eq.mp hp
    let q : Fin 8 → Int := fun r =>
      match r with
      | ⟨0, _⟩ => (v ⟨0, by decide⟩ + v ⟨1, by decide⟩) / 2
      | ⟨1, _⟩ => (v ⟨1, by decide⟩ - v ⟨0, by decide⟩) / 2
      | ⟨2, _⟩ => (v ⟨2, by decide⟩ + v ⟨3, by decide⟩) / 2
      | ⟨3, _⟩ => (v ⟨3, by decide⟩ - v ⟨2, by decide⟩) / 2
      | ⟨4, _⟩ => (v ⟨4, by decide⟩ + v ⟨5, by decide⟩) / 2
      | ⟨5, _⟩ => (v ⟨5, by decide⟩ - v ⟨4, by decide⟩) / 2
      | ⟨6, _⟩ => (v ⟨6, by decide⟩ + v ⟨7, by decide⟩) / 2
      | ⟨7, _⟩ => (v ⟨7, by decide⟩ - v ⟨6, by decide⟩) / 2
    have hP := phi8_eval q
    refine ⟨q, ?_, ?_⟩
    · unfold inD8
      rw [sumInt8_unfold]
      dsimp only [q]
      have hs0 := even_pair_sum_half _ _ hev0
      have hs1 := even_pair_sum_half _ _ hev1
      have hs2 := even_pair_sum_half _ _ hev2
      have hs3 := even_pair_sum_half _ _ hev3
      clear hP hbits hpp hp hev0 hev1 hev2 hev3 q
      omega
    · intro r
      match r with
      | ⟨0, _⟩ => rw [hP.1]; exact (even_pair_diff_half _ _ hev0).symm
      | ⟨1, _⟩ => rw [hP.2.1]; exact (even_pair_sum_half _ _ hev0).symm
      | ⟨2, _⟩ => rw [hP.2.2.1]; exact (even_pair_diff_half _ _ hev1).symm
      | ⟨3, _⟩ => rw [hP.2.2.2.1]; exact (even_pair_sum_half _ _ hev1).symm
      | ⟨4, _⟩ => rw [hP.2.2.2.2.1]; exact (even_pair_diff_half _ _ hev2).symm
      | ⟨5, _⟩ => rw [hP.2.2.2.2.2.1]; exact (even_pair_sum_half _ _ hev2).symm
      | ⟨6, _⟩ => rw [hP.2.2.2.2.2.2.1]; exact (even_pair_diff_half _ _ hev3).symm
      | ⟨7, _⟩ => rw [hP.2.2.2.2.2.2.2]; exact (even_pair_sum_half _ _ hev3).symm

private theorem phi8D8_surjective (pp : Fin 4 → Bool) (p : Bool) :
    ∃ v : Fin 8 → Int, phi8D8CosetBits v = (pp, p) := by
  let v : Fin 8 → Int := fun r =>
    match r with
    | ⟨0, _⟩ => if xor (pp ⟨0, by decide⟩) p then 1 else 0
    | ⟨1, _⟩ => if p then 1 else 0
    | ⟨2, _⟩ => if pp ⟨1, by decide⟩ then 1 else 0
    | ⟨3, _⟩ => 0
    | ⟨4, _⟩ => if pp ⟨2, by decide⟩ then 1 else 0
    | ⟨5, _⟩ => 0
    | ⟨6, _⟩ => if pp ⟨3, by decide⟩ then 1 else 0
    | ⟨7, _⟩ => 0
  refine ⟨v, ?_⟩
  unfold phi8D8CosetBits
  apply Prod.ext
  · funext j
    match j with
    | ⟨0, _⟩ =>
        change ((v ⟨0, by decide⟩ + v ⟨1, by decide⟩) % 2 != 0) = pp ⟨0, by decide⟩
        dsimp only [v]
        cases pp ⟨0, by decide⟩ <;> cases p <;> decide
    | ⟨1, _⟩ =>
        change ((v ⟨2, by decide⟩ + v ⟨3, by decide⟩) % 2 != 0) = pp ⟨1, by decide⟩
        dsimp only [v]
        cases pp ⟨1, by decide⟩ <;> decide
    | ⟨2, _⟩ =>
        change ((v ⟨4, by decide⟩ + v ⟨5, by decide⟩) % 2 != 0) = pp ⟨2, by decide⟩
        dsimp only [v]
        cases pp ⟨2, by decide⟩ <;> decide
    | ⟨3, _⟩ =>
        change ((v ⟨6, by decide⟩ + v ⟨7, by decide⟩) % 2 != 0) = pp ⟨3, by decide⟩
        dsimp only [v]
        cases pp ⟨3, by decide⟩ <;> decide
  · dsimp only [v]
    cases p <;> decide

private theorem int_mod2_sub_bne (a b : Int) :
    ((a - b) % 2 != 0) = xor (a % 2 != 0) (b % 2 != 0) := by
  have ha : a % 2 = 0 ∨ a % 2 = 1 := by omega
  have hb : b % 2 = 0 ∨ b % 2 = 1 := by omega
  rcases ha with ha | ha <;> rcases hb with hb | hb
  · have h : (a - b) % 2 = 0 := by omega
    rw [h, ha, hb]; rfl
  · have h : (a - b) % 2 = 1 := by omega
    rw [h, ha, hb]; rfl
  · have h : (a - b) % 2 = 1 := by omega
    rw [h, ha, hb]; rfl
  · have h : (a - b) % 2 = 0 := by omega
    rw [h, ha, hb]; rfl

/-! ### Group 1 (`U1.2` Part 2 — `B2`): Dual Linearity/Injectivity, MacWilliams, `L_5` Shell Classification, & Index Tower -/

private theorem gf32Xor_lt (a b : Fin 32) : a.val ^^^ b.val < 32 := by
  revert a b; decide

private theorem gf32Xor_val (a b : Fin 32) : (gf32Xor a b).val = a.val ^^^ b.val := by
  unfold gf32Xor
  exact Nat.mod_eq_of_lt (gf32Xor_lt a b)

private theorem gf32Xor_comm (a b : Fin 32) : gf32Xor a b = gf32Xor b a := by
  apply Fin.ext; rw [gf32Xor_val, gf32Xor_val, Nat.xor_comm]

private theorem gf32Xor_assoc (a b c : Fin 32) : gf32Xor (gf32Xor a b) c = gf32Xor a (gf32Xor b c) := by
  apply Fin.ext; rw [gf32Xor_val, gf32Xor_val, gf32Xor_val, gf32Xor_val, Nat.xor_assoc]

private theorem gf32Xor_self (a : Fin 32) : gf32Xor a a = 0 := by
  apply Fin.ext; rw [gf32Xor_val, Nat.xor_self]; rfl

private theorem gf32Xor_zero_left (a : Fin 32) : gf32Xor 0 a = a := by
  apply Fin.ext; rw [gf32Xor_val]; exact Nat.zero_xor a.val

private theorem gf32Xor_zero_right (a : Fin 32) : gf32Xor a 0 = a := by
  apply Fin.ext; rw [gf32Xor_val]; exact Nat.xor_zero a.val

private theorem gf32Xor_eq_zero_iff (a b : Fin 32) : gf32Xor a b = 0 ↔ a = b := by
  constructor
  · intro h
    calc a = gf32Xor a 0 := (gf32Xor_zero_right a).symm
      _ = gf32Xor a (gf32Xor b b) := by rw [gf32Xor_self]
      _ = gf32Xor (gf32Xor a b) b := (gf32Xor_assoc a b b).symm
      _ = gf32Xor 0 b := by rw [h]
      _ = b := gf32Xor_zero_left b
  · intro h; subst h; exact gf32Xor_self a

private def bit5 (a : Fin 32) (k : Fin 5) : Bool :=
  (a.val / (2 ^ k.val)) % 2 == 1

private theorem bit5_gf32Xor_0 (a b : Fin 32) :
    bit5 (gf32Xor a b) 0 = xor (bit5 a 0) (bit5 b 0) := by revert a b; decide

private theorem bit5_gf32Xor_1 (a b : Fin 32) :
    bit5 (gf32Xor a b) 1 = xor (bit5 a 1) (bit5 b 1) := by revert a b; decide

private theorem bit5_gf32Xor_2 (a b : Fin 32) :
    bit5 (gf32Xor a b) 2 = xor (bit5 a 2) (bit5 b 2) := by revert a b; decide

private theorem bit5_gf32Xor_3 (a b : Fin 32) :
    bit5 (gf32Xor a b) 3 = xor (bit5 a 3) (bit5 b 3) := by revert a b; decide

private theorem bit5_gf32Xor_4 (a b : Fin 32) :
    bit5 (gf32Xor a b) 4 = xor (bit5 a 4) (bit5 b 4) := by revert a b; decide

private theorem gf32_basis_expand (a : Fin 32) :
    a = gf32Xor (if bit5 a 0 then 1 else 0)
          (gf32Xor (if bit5 a 1 then 2 else 0)
            (gf32Xor (if bit5 a 2 then 4 else 0)
              (gf32Xor (if bit5 a 3 then 8 else 0)
                (if bit5 a 4 then 16 else 0)))) := by
  revert a; decide

private theorem gf32MulFast_basis (a b : Fin 32) :
    gf32MulFast a b =
      gf32Xor (if bit5 a 0 then gf32MulFast 1 b else 0)
        (gf32Xor (if bit5 a 1 then gf32MulFast 2 b else 0)
          (gf32Xor (if bit5 a 2 then gf32MulFast 4 b else 0)
            (gf32Xor (if bit5 a 3 then gf32MulFast 8 b else 0)
              (if bit5 a 4 then gf32MulFast 16 b else 0)))) := by
  revert a b; decide

private theorem gf32Mul_xor_left (a1 a2 b : Fin 32) :
    gf32Mul (gf32Xor a1 a2) b = gf32Xor (gf32Mul a1 b) (gf32Mul a2 b) := by
  rw [gf32Mul_eq_fast, gf32Mul_eq_fast, gf32Mul_eq_fast]
  rw [gf32MulFast_basis (gf32Xor a1 a2) b, gf32MulFast_basis a1 b, gf32MulFast_basis a2 b]
  have hbit : ∀ (p q : Bool) (v : Fin 32),
      (if xor p q then v else 0) = gf32Xor (if p then v else 0) (if q then v else 0) := by
    intro p q v
    cases p <;> cases q <;> simp [gf32Xor_self, gf32Xor_zero_left, gf32Xor_zero_right]
  rw [bit5_gf32Xor_0, bit5_gf32Xor_1, bit5_gf32Xor_2, bit5_gf32Xor_3, bit5_gf32Xor_4,
      hbit, hbit, hbit, hbit, hbit]
  have h2 : ∀ x0 x1 y0 y1 : Fin 32,
      gf32Xor (gf32Xor x0 x1) (gf32Xor y0 y1) = gf32Xor (gf32Xor x0 y0) (gf32Xor x1 y1) := by
    intro x0 x1 y0 y1
    rw [gf32Xor_assoc, ← gf32Xor_assoc x1 y0 y1, gf32Xor_comm x1 y0,
        gf32Xor_assoc y0 x1 y1, ← gf32Xor_assoc]
  have h5 : ∀ p0 p1 p2 p3 p4 q0 q1 q2 q3 q4 : Fin 32,
      gf32Xor (gf32Xor p0 q0) (gf32Xor (gf32Xor p1 q1) (gf32Xor (gf32Xor p2 q2)
        (gf32Xor (gf32Xor p3 q3) (gf32Xor p4 q4)))) =
      gf32Xor (gf32Xor p0 (gf32Xor p1 (gf32Xor p2 (gf32Xor p3 p4))))
              (gf32Xor q0 (gf32Xor q1 (gf32Xor q2 (gf32Xor q3 q4)))) := by
    intro p0 p1 p2 p3 p4 q0 q1 q2 q3 q4
    rw [h2 p3 q3 p4 q4, h2 p2 q2 (gf32Xor p3 p4) (gf32Xor q3 q4),
        h2 p1 q1 (gf32Xor p2 (gf32Xor p3 p4)) (gf32Xor q2 (gf32Xor q3 q4)),
        h2 p0 q0 (gf32Xor p1 (gf32Xor p2 (gf32Xor p3 p4))) (gf32Xor q1 (gf32Xor q2 (gf32Xor q3 q4)))]
  exact h5 _ _ _ _ _ _ _ _ _ _

private theorem dualEBCHCodeword_eq_fast (β γ x : Fin 32) (c : Bool) :
    dualEBCHCodeword β γ c x =
      xor (xor (gf32TraceFast (gf32Mul β (gf32Pow x 3))) (gf32TraceFast (gf32Mul γ x))) c := by
  unfold dualEBCHCodeword
  rw [gf32Trace_eq_fast, gf32Trace_xor]

private theorem dualEBCHCodeword_linear (β1 β2 γ1 γ2 x : Fin 32) (c1 c2 : Bool) :
    dualEBCHCodeword (gf32Xor β1 β2) (gf32Xor γ1 γ2) (xor c1 c2) x =
      xor (dualEBCHCodeword β1 γ1 c1 x) (dualEBCHCodeword β2 γ2 c2 x) := by
  rw [dualEBCHCodeword_eq_fast, dualEBCHCodeword_eq_fast, dualEBCHCodeword_eq_fast]
  rw [gf32Mul_xor_left, gf32Mul_xor_left]
  have htr : ∀ u v : Fin 32, gf32TraceFast (gf32Xor u v) = xor (gf32TraceFast u) (gf32TraceFast v) :=
    fun u v => gf32Trace_xor u v
  rw [htr, htr]
  cases gf32TraceFast (gf32Mul β1 (gf32Pow x 3)) <;>
    cases gf32TraceFast (gf32Mul β2 (gf32Pow x 3)) <;>
    cases gf32TraceFast (gf32Mul γ1 x) <;>
    cases gf32TraceFast (gf32Mul γ2 x) <;>
    cases c1 <;> cases c2 <;> rfl

private theorem dualEBCHWtOneFast_ne_zero (γ : Fin 32) (c : Bool) :
    dualEBCHWtOneFast γ c ≠ 0 := by
  revert γ c; decide

private theorem dualEBCHWtZeroFast_eq_zero (γ : Fin 32) (c : Bool) :
    dualEBCHWtZeroFast γ c = 0 → γ = 0 ∧ c = false := by
  revert γ c; decide

private theorem boolWt_eq_zero_iff : {n : Nat} → (p : Fin n → Bool) →
    (boolWt p = 0 ↔ ∀ i : Fin n, p i = false)
  | 0, _ => ⟨fun _ i => Fin.elim0 i, fun _ => rfl⟩
  | _ + 1, p => by
      simp only [boolWt]
      constructor
      · intro h i
        have h0 : (if p 0 then 1 else 0) = 0 := by omega
        have htail : boolWt (fun j => p j.succ) = 0 := by omega
        have hp0 : p 0 = false := by
          rcases Bool.eq_false_or_eq_true (p 0) with h' | h'
          · simp [h'] at h0
          · exact h'
        match i with
        | ⟨0, _⟩ => exact hp0
        | ⟨m + 1, hm⟩ => exact (boolWt_eq_zero_iff (fun j => p j.succ)).mp htail ⟨m, Nat.lt_of_succ_lt_succ hm⟩
      · intro hall
        have hp0 := hall 0
        have htail := (boolWt_eq_zero_iff (fun j => p j.succ)).mpr (fun j => hall j.succ)
        simp [hp0, htail]

private theorem dualEBCHCodeword_inj (β1 β2 γ1 γ2 : Fin 32) (c1 c2 : Bool)
    (heq : ∀ x : Fin 32, dualEBCHCodeword β1 γ1 c1 x = dualEBCHCodeword β2 γ2 c2 x) :
    β1 = β2 ∧ γ1 = γ2 ∧ c1 = c2 := by
  let β := gf32Xor β1 β2
  let γ := gf32Xor γ1 γ2
  let c := xor c1 c2
  have hzero : ∀ x : Fin 32, dualEBCHCodeword β γ c x = false := by
    intro x
    dsimp only [β, γ, c]
    rw [dualEBCHCodeword_linear, heq x]
    cases dualEBCHCodeword β2 γ2 c2 x <;> rfl
  have hwt0 : dualEBCHWt β γ c = 0 := (boolWt_eq_zero_iff _).mpr hzero
  have hβ0 : β = 0 := by
    by_cases hv : β.val = 0
    · exact Fin.ext hv
    · exfalso
      rw [dualEBCHWt_scale β γ c hv, dualEBCHWt_one_eq_fast] at hwt0
      exact dualEBCHWtOneFast_ne_zero _ c hwt0
  have hβeq : β1 = β2 := (gf32Xor_eq_zero_iff β1 β2).mp hβ0
  rw [hβ0] at hwt0
  change dualEBCHWt ⟨0, by decide⟩ γ c = 0 at hwt0
  rw [dualEBCHWt_zero_eq_fast] at hwt0
  obtain ⟨hγ0, hc0⟩ := dualEBCHWtZeroFast_eq_zero γ c hwt0
  have hγeq : γ1 = γ2 := (gf32Xor_eq_zero_iff γ1 γ2).mp hγ0
  have hceq : c1 = c2 := by
    dsimp only [c] at hc0
    cases c1 <;> cases c2 <;> simp at hc0 ⊢
  exact ⟨hβeq, hγeq, hceq⟩

/-! #### Fast Pascal-row DP for `binom`, `krawtchouk`, & `macWilliamsEBCHNum` -/

private def listGet0 : List Nat → Nat → Nat
  | [], _ => 0
  | a :: _, 0 => a
  | _ :: xs, k + 1 => listGet0 xs k

private def nextPascal : List Nat → List Nat
  | [] => []
  | [a] => [a]
  | a :: b :: rest => (a + b) :: nextPascal (b :: rest)

private theorem nextPascal_get0 : ∀ (l : List Nat) (k : Nat),
    listGet0 (nextPascal l) k = listGet0 l k + listGet0 l (k + 1)
  | [], _ => rfl
  | [_], 0 => by simp [nextPascal, listGet0]
  | [_], _ + 1 => rfl
  | _ :: _ :: _, 0 => rfl
  | _ :: b :: rest, k + 1 => nextPascal_get0 (b :: rest) k

private def pascalRow : Nat → List Nat
  | 0 => [1]
  | n + 1 => 1 :: nextPascal (pascalRow n)

private theorem binom_eq_pascal : ∀ (n k : Nat), binom n k = listGet0 (pascalRow n) k
  | 0, 0 => rfl
  | 0, _ + 1 => rfl
  | _ + 1, 0 => rfl
  | n + 1, k + 1 => by
      simp only [binom, pascalRow, listGet0, nextPascal_get0, binom_eq_pascal n k,
        binom_eq_pascal n (k + 1)]

private def krawtchoukFast (k j n : Nat) : Int :=
  let rowJ := pascalRow j
  let rowNJ := pascalRow (n - j)
  let rec go : Nat → Int
    | 0 => (listGet0 rowNJ k : Int)
    | r + 1 =>
      let sign : Int := if (r + 1) % 2 = 0 then 1 else -1
      let term : Int := sign * (listGet0 rowJ (r + 1) : Int) * (listGet0 rowNJ (k - (r + 1)) : Int)
      term + go r
  go k

private theorem krawtchouk_eq_fast (k j n : Nat) : krawtchouk k j n = krawtchoukFast k j n := by
  unfold krawtchouk krawtchoukFast
  have hgo : ∀ r : Nat, krawtchouk.go k j n r = krawtchoukFast.go k (pascalRow j) (pascalRow (n - j)) r := by
    intro r
    induction r with
    | zero =>
        change (binom (n - j) k : Int) = (listGet0 (pascalRow (n - j)) k : Int)
        rw [binom_eq_pascal]
    | succ m ih =>
        change (if (m + 1) % 2 = 0 then (1 : Int) else -1) * (binom j (m + 1) : Int) *
            (binom (n - j) (k - (m + 1)) : Int) + krawtchouk.go k j n m =
          (if (m + 1) % 2 = 0 then (1 : Int) else -1) * (listGet0 (pascalRow j) (m + 1) : Int) *
            (listGet0 (pascalRow (n - j)) (k - (m + 1)) : Int) +
            krawtchoukFast.go k (pascalRow j) (pascalRow (n - j)) m
        rw [binom_eq_pascal, binom_eq_pascal, ih]
  exact hgo k

private def macWilliamsEBCHNumFast (k : Nat) : Int :=
  1 * krawtchoukFast k 0 32 +
  496 * krawtchoukFast k 12 32 +
  1054 * krawtchoukFast k 16 32 +
  496 * krawtchoukFast k 20 32 +
  1 * krawtchoukFast k 32 32

private theorem macWilliamsEBCHNum_eq_fast (k : Nat) :
    macWilliamsEBCHNum k = macWilliamsEBCHNumFast k := by
  unfold macWilliamsEBCHNum macWilliamsEBCHNumFast
  rw [krawtchouk_eq_fast, krawtchouk_eq_fast, krawtchouk_eq_fast,
      krawtchouk_eq_fast, krawtchouk_eq_fast]

/-! #### `sumInt`, `sumOverWeight`, Krawtchouk Character-Sum, & Binary MacWilliams -/

private theorem sumInt_congr : {n : Nat} → {f g : Fin n → Int} →
    (∀ i, f i = g i) → sumInt f = sumInt g
  | 0, _, _, _ => rfl
  | _ + 1, _, _, h => by simp only [sumInt]; rw [h 0, sumInt_congr (fun i => h i.succ)]

private theorem sumInt_add : {n : Nat} → (f g : Fin n → Int) →
    sumInt (fun i => f i + g i) = sumInt f + sumInt g
  | 0, _, _ => rfl
  | _ + 1, f, g => by simp only [sumInt, sumInt_add (fun i => f i.succ) (fun i => g i.succ)]; omega

private theorem sumInt_mul_left : {n : Nat} → (c : Int) → (f : Fin n → Int) →
    sumInt (fun i => c * f i) = c * sumInt f
  | 0, c, _ => by simp [sumInt]
  | _ + 1, c, f => by
      simp only [sumInt, sumInt_mul_left c (fun i => f i.succ)]
      grind

private theorem sumInt_const : {n : Nat} → (c : Int) →
    sumInt (fun (_ : Fin n) => c) = (n : Int) * c
  | 0, _ => by simp [sumInt]
  | n + 1, c => by
      simp only [sumInt, sumInt_const c]
      have : ((n + 1 : Nat) : Int) = (n : Int) + 1 := by omega
      rw [this]; grind

private theorem sumInt_neg : {n : Nat} → (f : Fin n → Int) →
    sumInt (fun i => -f i) = -sumInt f
  | 0, _ => rfl
  | _ + 1, f => by simp only [sumInt, sumInt_neg (fun i => f i.succ)]; omega

private theorem sumInt_snoc : {n : Nat} → (f : Fin (n + 1) → Int) →
    sumInt f = sumInt (fun i : Fin n => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) +
      f ⟨n, Nat.lt_succ_self n⟩
  | 0, f => by simp [sumInt]
  | n + 1, f => by
      have ih := sumInt_snoc (fun i : Fin (n + 1) => f i.succ)
      change f 0 + sumInt (fun i : Fin (n + 1) => f i.succ) =
        (f ⟨0, Nat.lt_succ_of_lt (Nat.zero_lt_succ n)⟩ +
          sumInt (fun i : Fin n => f ⟨(Fin.succ i).val, Nat.lt_succ_of_lt (Fin.succ i).isLt⟩)) +
        f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩
      rw [ih]
      have h0 : (⟨0, Nat.lt_succ_of_lt (Nat.zero_lt_succ n)⟩ : Fin (n + 2)) = 0 := rfl
      have htail : (fun i : Fin n => f (Fin.succ ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)) =
          (fun i : Fin n => f ⟨(Fin.succ i).val, Nat.lt_succ_of_lt (Fin.succ i).isLt⟩) := rfl
      have hlast : f (Fin.succ ⟨n, Nat.lt_succ_self n⟩) = f ⟨n + 1, Nat.lt_succ_self (n + 1)⟩ := rfl
      rw [h0, htail, hlast]; omega

private def sumIntList {α : Type} (f : α → Int) : List α → Int
  | [] => 0
  | x :: xs => f x + sumIntList f xs

private theorem sumInt_eq_sumList : {n : Nat} → (f : Fin n → Int) →
    sumInt f = sumIntList f (List.finRange n)
  | 0, _ => rfl
  | _ + 1, f => by
      simp only [sumInt, List.finRange_succ, sumIntList]
      have hmap : ∀ (l : List (Fin _)),
          sumIntList f (l.map Fin.succ) = sumIntList (fun i => f i.succ) l := by
        intro l
        induction l with
        | nil => rfl
        | cons x xs ih => simp [sumIntList, ih]
      rw [hmap, sumInt_eq_sumList (fun i => f i.succ)]

private theorem sumIntList_map {α β : Type} (f : β → Int) (g : α → β) (l : List α) :
    sumIntList f (l.map g) = sumIntList (fun x => f (g x)) l := by
  induction l with
  | nil => rfl
  | cons x xs ih => simp [sumIntList, ih]

private theorem sumIntList_perm_eq {α : Type} (f : α → Int) {l1 l2 : List α}
    (h : List.Perm l1 l2) : sumIntList f l1 = sumIntList f l2 := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp [sumIntList, ih]
  | swap x y l => simp [sumIntList]; omega
  | trans _ _ ih1 ih2 => omega

private theorem sumInt_comp_bijective {n : Nat} (f : Fin n → Int)
    (e eInv : Fin n → Fin n) (hl : ∀ x, eInv (e x) = x) (hr : ∀ y, e (eInv y) = y) :
    sumInt (fun x => f (e x)) = sumInt f := by
  rw [sumInt_eq_sumList, sumInt_eq_sumList, ← sumIntList_map]
  exact sumIntList_perm_eq f (perm_finRange_of_bijective e eInv hl hr)

private theorem sumInt_three_vals : {n : Nat} → (f : Fin n → Nat) → (g : Nat → Int) →
    (w1 w2 w3 : Nat) → w1 ≠ w2 → w1 ≠ w3 → w2 ≠ w3 →
    (∀ i : Fin n, f i = w1 ∨ f i = w2 ∨ f i = w3) →
    sumInt (fun i => g (f i)) =
      (boolWt (fun i => f i == w1) : Int) * g w1 +
      (boolWt (fun i => f i == w2) : Int) * g w2 +
      (boolWt (fun i => f i == w3) : Int) * g w3
  | 0, _, _, _, _, _, _, _, _, _ => by simp [sumInt, boolWt]
  | _ + 1, f, g, w1, w2, w3, h12, h13, h23, hval => by
      simp only [sumInt, boolWt]
      rw [sumInt_three_vals (fun i => f i.succ) g w1 w2 w3 h12 h13 h23 (fun i => hval i.succ)]
      rcases hval 0 with h0 | h0 | h0
      · have hb1 : (w1 == w1) = true := beq_self_eq_true w1
        have hb2 : (w1 == w2) = false := beq_false_of_ne h12
        have hb3 : (w1 == w3) = false := beq_false_of_ne h13
        simp only [h0, hb1, hb2, hb3, ↓reduceIte, Bool.false_eq_true, Nat.zero_add]
        grind
      · have hb1 : (w2 == w1) = false := beq_false_of_ne (Ne.symm h12)
        have hb2 : (w2 == w2) = true := beq_self_eq_true w2
        have hb3 : (w2 == w3) = false := beq_false_of_ne h23
        simp only [h0, hb1, hb2, hb3, ↓reduceIte, Bool.false_eq_true, Nat.zero_add]
        grind
      · have hb1 : (w3 == w1) = false := beq_false_of_ne (Ne.symm h13)
        have hb2 : (w3 == w2) = false := beq_false_of_ne (Ne.symm h23)
        have hb3 : (w3 == w3) = true := beq_self_eq_true w3
        simp only [h0, hb1, hb2, hb3, ↓reduceIte, Bool.false_eq_true, Nat.zero_add]
        grind

private theorem boolCons_eta {n : Nat} (b : Fin (n + 1) → Bool) :
    boolCons (b 0) (fun i => b i.succ) = b := by
  funext i
  match i with
  | ⟨0, _⟩ => rfl
  | ⟨_ + 1, _⟩ => rfl

private theorem boolChar_cons {n : Nat} (b0 v0 : Bool) (g v : Fin n → Bool) :
    boolChar (boolCons b0 g) (boolCons v0 v) =
      (if b0 && v0 then -1 else 1) * boolChar g v := by
  unfold boolChar
  change (if ((if b0 && v0 then 1 else 0) + boolWt (fun i => g i && v i)) % 2 = 0 then (1 : Int) else -1) =
    (if b0 && v0 then -1 else 1) * (if boolWt (fun i => g i && v i) % 2 = 0 then 1 else -1)
  cases b0 <;> cases v0 <;> simp <;>
    (by_cases h : boolWt (fun i => g i && v i) % 2 = 0
     · have h1 : (1 + boolWt (fun i => g i && v i)) % 2 ≠ 0 := by omega
       simp [h, h1]
     · have h1 : (1 + boolWt (fun i => g i && v i)) % 2 = 0 := by omega
       simp [h, h1])

private theorem boolChar_xor_right {n : Nat} (b u v : Fin n → Bool) :
    boolChar b (fun i => xor (u i) (v i)) = boolChar b u * boolChar b v := by
  unfold boolChar
  have hfun : (fun i => b i && xor (u i) (v i)) =
      (fun i => xor (b i && u i) (b i && v i)) := by
    funext i; cases b i <;> cases u i <;> cases v i <;> rfl
  rw [hfun, boolWt_xor_mod2]
  have hu : boolWt (fun i => b i && u i) % 2 = 0 ∨ boolWt (fun i => b i && u i) % 2 = 1 := by omega
  have hv : boolWt (fun i => b i && v i) % 2 = 0 ∨ boolWt (fun i => b i && v i) % 2 = 1 := by omega
  rcases hu with hu | hu <;> rcases hv with hv | hv
  · have h : (boolWt (fun i => b i && u i) + boolWt (fun i => b i && v i)) % 2 = 0 := by omega
    simp [hu, hv, h]
  · have h : (boolWt (fun i => b i && u i) + boolWt (fun i => b i && v i)) % 2 ≠ 0 := by omega
    simp [hu, hv, h]
  · have h : (boolWt (fun i => b i && u i) + boolWt (fun i => b i && v i)) % 2 ≠ 0 := by omega
    simp [hu, hv, h]
  · have h : (boolWt (fun i => b i && u i) + boolWt (fun i => b i && v i)) % 2 = 0 := by omega
    simp [hu, hv, h]

private theorem sumOverWeight_congr : (n k : Nat) → {f g : (Fin n → Bool) → Int} →
    (∀ b, f b = g b) → sumOverWeight n k f = sumOverWeight n k g
  | 0, 0, _, _, h => h _
  | 0, _ + 1, _, _, _ => rfl
  | n + 1, k, f, g, h => by
      simp only [sumOverWeight]
      rw [sumOverWeight_congr n k (fun u => h (boolCons false u))]
      cases k with
      | zero => rfl
      | succ k' => dsimp only; rw [sumOverWeight_congr n k' (fun u => h (boolCons true u))]

private theorem sumOverWeight_add : (n k : Nat) → (f g : (Fin n → Bool) → Int) →
    sumOverWeight n k (fun b => f b + g b) = sumOverWeight n k f + sumOverWeight n k g
  | 0, 0, _, _ => rfl
  | 0, _ + 1, _, _ => rfl
  | n + 1, k, f, g => by
      simp only [sumOverWeight]
      rw [sumOverWeight_add n k (fun u => f (boolCons false u)) (fun u => g (boolCons false u))]
      cases k with
      | zero => simp
      | succ k' =>
          dsimp only
          rw [sumOverWeight_add n k' (fun u => f (boolCons true u)) (fun u => g (boolCons true u))]
          omega

private theorem sumOverWeight_mul_left : (n k : Nat) → (c : Int) → (f : (Fin n → Bool) → Int) →
    sumOverWeight n k (fun b => c * f b) = c * sumOverWeight n k f
  | 0, 0, _, _ => rfl
  | 0, _ + 1, c, _ => by simp [sumOverWeight]
  | n + 1, k, c, f => by
      simp only [sumOverWeight]
      rw [sumOverWeight_mul_left n k c (fun u => f (boolCons false u))]
      cases k with
      | zero => simp
      | succ k' =>
          dsimp only
          rw [sumOverWeight_mul_left n k' c (fun u => f (boolCons true u))]
          grind

private theorem sumOverWeight_zero_of_lt : (n k : Nat) → (f : (Fin n → Bool) → Int) →
    n < k → sumOverWeight n k f = 0
  | 0, 0, _, h => by omega
  | 0, _ + 1, _, _ => rfl
  | n + 1, 0, _, h => by omega
  | n + 1, k' + 1, f, h => by
      simp only [sumOverWeight]
      rw [sumOverWeight_zero_of_lt n (k' + 1) _ (by omega),
          sumOverWeight_zero_of_lt n k' _ (by omega)]
      rfl

private theorem sumOverWeight_nonneg : (n k : Nat) → (f : (Fin n → Bool) → Int) →
    (∀ b, 0 ≤ f b) → 0 ≤ sumOverWeight n k f
  | 0, 0, f, hf => hf _
  | 0, _ + 1, _, _ => Int.le_refl 0
  | n + 1, k, f, hf => by
      simp only [sumOverWeight]
      have h1 := sumOverWeight_nonneg n k (fun u => f (boolCons false u)) (fun u => hf _)
      cases k with
      | zero => dsimp only; omega
      | succ k' =>
          dsimp only
          have h2 := sumOverWeight_nonneg n k' (fun u => f (boolCons true u)) (fun u => hf _)
          omega

private theorem sumOverWeight_ge_point : (n k : Nat) → (f : (Fin n → Bool) → Int) →
    (∀ b, 0 ≤ f b) → ∀ (b0 : Fin n → Bool), boolWt b0 = k → f b0 ≤ sumOverWeight n k f
  | 0, 0, f, _, b0, _ => by
      have heq : b0 = fun i => Fin.elim0 i := funext fun i => Fin.elim0 i
      rw [heq]; exact Int.le_refl _
  | 0, _ + 1, _, _, b0, hk => by simp [boolWt] at hk
  | n + 1, k, f, hf, b0, hk => by
      simp only [sumOverWeight]
      have htail_wt : boolWt b0 = (if b0 0 then 1 else 0) + boolWt (fun i => b0 i.succ) := rfl
      rcases Bool.eq_false_or_eq_true (b0 0) with h0 | h0
      · simp only [h0, ↓reduceIte] at htail_wt
        cases k with
        | zero => omega
        | succ k' =>
            dsimp only
            have hkw : boolWt (fun i => b0 i.succ) = k' := by omega
            have ih := sumOverWeight_ge_point n k' (fun u => f (boolCons true u)) (fun u => hf _)
              (fun i => b0 i.succ) hkw
            have heta : boolCons true (fun i => b0 i.succ) = b0 := by
              rw [← h0]; exact boolCons_eta b0
            rw [heta] at ih
            have h1 := sumOverWeight_nonneg n (k' + 1) (fun u => f (boolCons false u)) (fun u => hf _)
            omega
      · have hkw : boolWt (fun i => b0 i.succ) = k := by simp [h0] at htail_wt; omega
        have ih := sumOverWeight_ge_point n k (fun u => f (boolCons false u)) (fun u => hf _)
          (fun i => b0 i.succ) hkw
        have heta : boolCons false (fun i => b0 i.succ) = b0 := by
          rw [← h0]; exact boolCons_eta b0
        rw [heta] at ih
        cases k with
        | zero => dsimp only; omega
        | succ k' =>
            dsimp only
            have h2 := sumOverWeight_nonneg n k' (fun u => f (boolCons true u)) (fun u => hf _)
            omega

private theorem sumOverWeight_swap_sumInt : {m : Nat} → (n k : Nat) →
    (F : Fin m → (Fin n → Bool) → Int) →
    sumOverWeight n k (fun b => sumInt (fun i => F i b)) =
      sumInt (fun i => sumOverWeight n k (fun b => F i b))
  | 0, n, k, _ => by
      simp only [sumInt]
      have h0 : ∀ (n k : Nat), sumOverWeight n k (fun _ => (0 : Int)) = 0 := by
        intro n
        induction n with
        | zero => intro k; cases k <;> rfl
        | succ n' ih =>
            intro k; simp only [sumOverWeight, ih k]
            cases k with
            | zero => rfl
            | succ k' => dsimp only; rw [ih k']; rfl
      exact h0 n k
  | _ + 1, n, k, F => by
      simp only [sumInt]
      rw [sumOverWeight_add, sumOverWeight_swap_sumInt n k (fun i b => F i.succ b)]

private theorem krawtchouk_go_false (k' j n : Nat) (hjn : j ≤ n) :
    ∀ r : Nat, r ≤ k' →
      krawtchouk.go (k' + 1) j (n + 1) r =
        krawtchouk.go (k' + 1) j n r + krawtchouk.go k' j n r := by
  intro r
  induction r with
  | zero =>
      intro _
      change (binom ((n + 1) - j) (k' + 1) : Int) =
        (binom (n - j) (k' + 1) : Int) + (binom (n - j) k' : Int)
      have hsub : (n + 1) - j = (n - j) + 1 := by omega
      rw [hsub, binom]; omega
  | succ m ih =>
      intro hm
      change (if (m + 1) % 2 = 0 then (1 : Int) else -1) * (binom j (m + 1) : Int) *
          (binom ((n + 1) - j) ((k' + 1) - (m + 1)) : Int) + krawtchouk.go (k' + 1) j (n + 1) m =
        ((if (m + 1) % 2 = 0 then (1 : Int) else -1) * (binom j (m + 1) : Int) *
          (binom (n - j) ((k' + 1) - (m + 1)) : Int) + krawtchouk.go (k' + 1) j n m) +
        ((if (m + 1) % 2 = 0 then (1 : Int) else -1) * (binom j (m + 1) : Int) *
          (binom (n - j) (k' - (m + 1)) : Int) + krawtchouk.go k' j n m)
      have hsub1 : (n + 1) - j = (n - j) + 1 := by omega
      have hsub2 : (k' + 1) - (m + 1) = (k' - (m + 1)) + 1 := by omega
      rw [hsub1, hsub2, binom, ih (by omega)]
      have hcast : ((binom (n - j) (k' - (m + 1)) + binom (n - j) ((k' - (m + 1)) + 1) : Nat) : Int) =
          (binom (n - j) (k' - (m + 1)) : Int) + (binom (n - j) ((k' - (m + 1)) + 1) : Int) := by omega
      rw [hcast]; grind

private theorem krawtchouk_go_true (k' j n : Nat) :
    ∀ r : Nat, r ≤ k' →
      krawtchouk.go (k' + 1) (j + 1) (n + 1) (r + 1) =
        krawtchouk.go (k' + 1) j n (r + 1) - krawtchouk.go k' j n r := by
  intro r
  induction r with
  | zero =>
      intro _
      change (if 1 % 2 = 0 then (1 : Int) else -1) * (binom (j + 1) 1 : Int) *
          (binom ((n + 1) - (j + 1)) ((k' + 1) - 1) : Int) +
          (binom ((n + 1) - (j + 1)) (k' + 1) : Int) =
        ((if 1 % 2 = 0 then (1 : Int) else -1) * (binom j 1 : Int) *
          (binom (n - j) ((k' + 1) - 1) : Int) + (binom (n - j) (k' + 1) : Int)) -
        (binom (n - j) k' : Int)
      have hsub1 : (n + 1) - (j + 1) = n - j := by omega
      have hsub2 : (k' + 1) - 1 = k' := by omega
      have hb : binom (j + 1) 1 = 1 + binom j 1 := by simp [binom]
      rw [hsub1, hsub2, hb]
      have hcast : ((1 + binom j 1 : Nat) : Int) = 1 + (binom j 1 : Int) := by omega
      rw [hcast]; grind
  | succ m ih =>
      intro hm
      change (if (m + 2) % 2 = 0 then (1 : Int) else -1) * (binom (j + 1) (m + 2) : Int) *
          (binom ((n + 1) - (j + 1)) ((k' + 1) - (m + 2)) : Int) +
          krawtchouk.go (k' + 1) (j + 1) (n + 1) (m + 1) =
        ((if (m + 2) % 2 = 0 then (1 : Int) else -1) * (binom j (m + 2) : Int) *
          (binom (n - j) ((k' + 1) - (m + 2)) : Int) + krawtchouk.go (k' + 1) j n (m + 1)) -
        ((if (m + 1) % 2 = 0 then (1 : Int) else -1) * (binom j (m + 1) : Int) *
          (binom (n - j) (k' - (m + 1)) : Int) + krawtchouk.go k' j n m)
      have hsub1 : (n + 1) - (j + 1) = n - j := by omega
      have hsub2 : (k' + 1) - (m + 2) = k' - (m + 1) := by omega
      have hb : binom (j + 1) (m + 2) = binom j (m + 1) + binom j (m + 2) := rfl
      have hsign : (if (m + 2) % 2 = 0 then (1 : Int) else -1) =
          -(if (m + 1) % 2 = 0 then (1 : Int) else -1) := by
        by_cases hpar : (m + 1) % 2 = 0
        · have hne : (m + 2) % 2 ≠ 0 := by omega
          simp only [hpar, hne, ↓reduceIte]
        · have heq : (m + 2) % 2 = 0 := by omega
          simp only [hpar, heq, ↓reduceIte]; rfl
      rw [hsub1, hsub2, hb, ih (by omega), hsign]
      have hcast : ((binom j (m + 1) + binom j (m + 2) : Nat) : Int) =
          (binom j (m + 1) : Int) + (binom j (m + 2) : Int) := by omega
      rw [hcast]; grind

private theorem krawtchouk_pascal_false (k' j n : Nat) (hjn : j ≤ n) :
    krawtchouk (k' + 1) j (n + 1) = krawtchouk (k' + 1) j n + krawtchouk k' j n := by
  unfold krawtchouk
  change (if (k' + 1) % 2 = 0 then (1 : Int) else -1) * (binom j (k' + 1) : Int) *
      (binom ((n + 1) - j) ((k' + 1) - (k' + 1)) : Int) + krawtchouk.go (k' + 1) j (n + 1) k' =
    ((if (k' + 1) % 2 = 0 then (1 : Int) else -1) * (binom j (k' + 1) : Int) *
      (binom (n - j) ((k' + 1) - (k' + 1)) : Int) + krawtchouk.go (k' + 1) j n k') + krawtchouk.go k' j n k'
  rw [Nat.sub_self, krawtchouk_go_false k' j n hjn k' (Nat.le_refl k')]
  simp [binom]; omega

private theorem krawtchouk_pascal_true (k' j n : Nat) :
    krawtchouk (k' + 1) (j + 1) (n + 1) = krawtchouk (k' + 1) j n - krawtchouk k' j n :=
  krawtchouk_go_true k' j n k' (Nat.le_refl k')

private theorem sumOverWeight_boolChar : (n k : Nat) → (v : Fin n → Bool) →
    sumOverWeight n k (fun b => boolChar b v) = krawtchouk k (boolWt v) n
  | 0, 0, _ => by simp [sumOverWeight, boolChar, boolWt, krawtchouk, krawtchouk.go, binom]
  | 0, k' + 1, _ => by
      simp only [sumOverWeight, boolWt, krawtchouk]
      have hgo : ∀ r : Nat, krawtchouk.go (k' + 1) 0 0 r = 0 := by
        intro r
        induction r with
        | zero => simp [krawtchouk.go, binom]
        | succ m ih =>
            change (if (m + 1) % 2 = 0 then (1 : Int) else -1) * (binom 0 (m + 1) : Int) * _ +
              krawtchouk.go (k' + 1) 0 0 m = 0
            simp [binom, ih]
      exact (hgo (k' + 1)).symm
  | n + 1, k, v => by
      have hv_eta : v = boolCons (v 0) (fun i => v i.succ) := (boolCons_eta v).symm
      have hv_wt : boolWt v = (if v 0 then 1 else 0) + boolWt (fun i => v i.succ) := rfl
      have hjn : boolWt (fun i => v i.succ) ≤ n := boolWt_le_n _
      simp only [sumOverWeight]
      have h1 : sumOverWeight n k (fun g => boolChar (boolCons false g) v) =
          krawtchouk k (boolWt (fun i => v i.succ)) n := by
        have hc : ∀ g : Fin n → Bool, boolChar (boolCons false g) v = boolChar g (fun i => v i.succ) := by
          intro g
          have hstep := congrArg (boolChar (boolCons false g)) hv_eta
          rw [hstep, boolChar_cons]; simp
        rw [sumOverWeight_congr n k hc]
        exact sumOverWeight_boolChar n k (fun i => v i.succ)
      rw [h1]
      cases k with
      | zero =>
          dsimp only; simp only [Int.add_zero, krawtchouk, krawtchouk.go, binom]
      | succ k' =>
          dsimp only
          rcases Bool.eq_false_or_eq_true (v 0) with h0 | h0
          · have h2 : sumOverWeight n k' (fun g => boolChar (boolCons true g) v) =
                -krawtchouk k' (boolWt (fun i => v i.succ)) n := by
              have hc : ∀ g : Fin n → Bool, boolChar (boolCons true g) v =
                  (-1) * boolChar g (fun i => v i.succ) := by
                intro g
                have hstep := congrArg (boolChar (boolCons true g)) hv_eta
                rw [hstep, boolChar_cons, h0]; simp
              rw [sumOverWeight_congr n k' hc, sumOverWeight_mul_left,
                  sumOverWeight_boolChar n k' (fun i => v i.succ)]
              omega
            rw [h2, hv_wt]
            simp only [h0, ↓reduceIte]
            have hadd : 1 + boolWt (fun i => v i.succ) = boolWt (fun i => v i.succ) + 1 := by omega
            rw [hadd, krawtchouk_pascal_true]; omega
          · have h2 : sumOverWeight n k' (fun g => boolChar (boolCons true g) v) =
                krawtchouk k' (boolWt (fun i => v i.succ)) n := by
              have hc : ∀ g : Fin n → Bool, boolChar (boolCons true g) v = boolChar g (fun i => v i.succ) := by
                intro g
                have hstep := congrArg (boolChar (boolCons true g)) hv_eta
                rw [hstep, boolChar_cons, h0]; simp
              rw [sumOverWeight_congr n k' hc]
              exact sumOverWeight_boolChar n k' (fun i => v i.succ)
            rw [h2, hv_wt]
            simp only [h0, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
            exact (krawtchouk_pascal_false k' (boolWt (fun i => v i.succ)) n hjn).symm

private def dualCharSum (b : Fin 32 → Bool) : Int :=
  sumInt (fun β : Fin 32 => sumInt (fun γ : Fin 32 =>
    boolChar b (dualEBCHCodeword β γ false) + boolChar b (dualEBCHCodeword β γ true)))

private theorem dualCharSum_eq (b : Fin 32 → Bool) :
    dualCharSum b = @ite Int (inEBCH b) (Classical.propDecidable _) 2048 0 := by
  by_cases hb : inEBCH b
  · simp only [hb, ↓reduceIte]
    unfold dualCharSum
    have h1 : ∀ β γ : Fin 32, ∀ c : Bool, boolChar b (dualEBCHCodeword β γ c) = 1 := by
      intro β γ c; unfold boolChar; simp only [hb β γ c, ↓reduceIte]
    rw [sumInt_congr (fun β => sumInt_congr (fun γ => by rw [h1 β γ false, h1 β γ true]))]
    rw [sumInt_congr (fun _ => sumInt_const (n := 32) (1 + 1)), sumInt_const (n := 32)]
    decide
  · simp only [hb, ↓reduceIte]
    have hex : ∃ (β0 γ0 : Fin 32) (c0 : Bool),
        boolWt (fun x => b x && dualEBCHCodeword β0 γ0 c0 x) % 2 ≠ 0 := by
      unfold inEBCH at hb
      exact Classical.byContradiction fun hne => hb fun β γ c =>
        Classical.byContradiction fun hodd => hne ⟨β, γ, c, hodd⟩
    rcases hex with ⟨β0, γ0, c0, hodd⟩
    have hchar0 : boolChar b (dualEBCHCodeword β0 γ0 c0) = -1 := by
      unfold boolChar; simp only [hodd, ↓reduceIte]
    have hshift : ∀ β γ : Fin 32,
        boolChar b (dualEBCHCodeword (gf32Xor β β0) (gf32Xor γ γ0) false) +
          boolChar b (dualEBCHCodeword (gf32Xor β β0) (gf32Xor γ γ0) true) =
        -(boolChar b (dualEBCHCodeword β γ false) + boolChar b (dualEBCHCodeword β γ true)) := by
      intro β γ
      have hstep : ∀ c : Bool,
          boolChar b (dualEBCHCodeword (gf32Xor β β0) (gf32Xor γ γ0) (xor c c0)) =
            -boolChar b (dualEBCHCodeword β γ c) := by
        intro c
        have hlin : dualEBCHCodeword (gf32Xor β β0) (gf32Xor γ γ0) (xor c c0) =
            fun x => xor (dualEBCHCodeword β γ c x) (dualEBCHCodeword β0 γ0 c0 x) :=
          funext fun x => dualEBCHCodeword_linear β β0 γ γ0 x c c0
        rw [hlin, boolChar_xor_right, hchar0]; omega
      cases c0
      · have hf := hstep false; have ht := hstep true
        simp only [Bool.xor_false] at hf ht; omega
      · have hf := hstep false; have ht := hstep true
        simp only [Bool.false_xor, Bool.true_xor, Bool.not_true] at hf ht; omega
    have hinv : dualCharSum b = -dualCharSum b := by
      unfold dualCharSum
      have hβ : sumInt (fun β : Fin 32 => sumInt (fun γ : Fin 32 =>
            boolChar b (dualEBCHCodeword (gf32Xor β β0) (gf32Xor γ γ0) false) +
              boolChar b (dualEBCHCodeword (gf32Xor β β0) (gf32Xor γ γ0) true))) =
          sumInt (fun β : Fin 32 => sumInt (fun γ : Fin 32 =>
            boolChar b (dualEBCHCodeword β γ false) +
              boolChar b (dualEBCHCodeword β γ true))) := by
        have hγ : ∀ β : Fin 32,
            sumInt (fun γ : Fin 32 =>
              boolChar b (dualEBCHCodeword (gf32Xor β β0) (gf32Xor γ γ0) false) +
                boolChar b (dualEBCHCodeword (gf32Xor β β0) (gf32Xor γ γ0) true)) =
            sumInt (fun γ : Fin 32 =>
              boolChar b (dualEBCHCodeword (gf32Xor β β0) γ false) +
                boolChar b (dualEBCHCodeword (gf32Xor β β0) γ true)) := fun β =>
          sumInt_comp_bijective
            (fun γ => boolChar b (dualEBCHCodeword (gf32Xor β β0) γ false) +
              boolChar b (dualEBCHCodeword (gf32Xor β β0) γ true))
            (fun γ => gf32Xor γ γ0) (fun γ => gf32Xor γ γ0)
            (fun γ => by rw [gf32Xor_assoc, gf32Xor_self, gf32Xor_zero_right])
            (fun γ => by rw [gf32Xor_assoc, gf32Xor_self, gf32Xor_zero_right])
        rw [sumInt_congr hγ]
        exact sumInt_comp_bijective
          (fun β => sumInt (fun γ : Fin 32 =>
            boolChar b (dualEBCHCodeword β γ false) + boolChar b (dualEBCHCodeword β γ true)))
          (fun β => gf32Xor β β0) (fun β => gf32Xor β β0)
          (fun β => by rw [gf32Xor_assoc, gf32Xor_self, gf32Xor_zero_right])
          (fun β => by rw [gf32Xor_assoc, gf32Xor_self, gf32Xor_zero_right])
      calc sumInt (fun β : Fin 32 => sumInt (fun γ : Fin 32 =>
              boolChar b (dualEBCHCodeword β γ false) + boolChar b (dualEBCHCodeword β γ true)))
          = sumInt (fun β : Fin 32 => sumInt (fun γ : Fin 32 =>
              boolChar b (dualEBCHCodeword (gf32Xor β β0) (gf32Xor γ γ0) false) +
                boolChar b (dualEBCHCodeword (gf32Xor β β0) (gf32Xor γ γ0) true))) := hβ.symm
        _ = sumInt (fun β : Fin 32 => sumInt (fun γ : Fin 32 =>
              -(boolChar b (dualEBCHCodeword β γ false) + boolChar b (dualEBCHCodeword β γ true)))) :=
            sumInt_congr (fun β => sumInt_congr (fun γ => hshift β γ))
        _ = -(sumInt (fun β : Fin 32 => sumInt (fun γ : Fin 32 =>
              boolChar b (dualEBCHCodeword β γ false) + boolChar b (dualEBCHCodeword β γ true)))) := by
            rw [sumInt_congr (fun β => sumInt_neg _), sumInt_neg]
    omega

private theorem dualEBCHWt_one_vals (γ : Fin 32) (c : Bool) :
    dualEBCHWt ⟨1, by decide⟩ γ c = 12 ∨ dualEBCHWt ⟨1, by decide⟩ γ c = 16 ∨
      dualEBCHWt ⟨1, by decide⟩ γ c = 20 := by
  rw [dualEBCHWt_one_eq_fast]; revert γ c; decide

private theorem dualEBCHWt_zero_vals (γ : Fin 32) (c : Bool) :
    dualEBCHWt ⟨0, by decide⟩ γ c = 0 ∨ dualEBCHWt ⟨0, by decide⟩ γ c = 16 ∨
      dualEBCHWt ⟨0, by decide⟩ γ c = 32 := by
  rw [dualEBCHWt_zero_eq_fast]; revert γ c; decide

private theorem macWilliams_ebch (k : Nat) :
    2048 * ebchWeightCount k = macWilliamsEBCHNum k := by
  unfold ebchWeightCount
  rw [← sumOverWeight_mul_left]
  have h1 : sumOverWeight 32 k (fun b => 2048 * @ite Int (inEBCH b) (Classical.propDecidable _) 1 0) =
      sumOverWeight 32 k dualCharSum :=
    sumOverWeight_congr 32 k (fun b => by
      rw [dualCharSum_eq]
      by_cases hb : inEBCH b <;> simp [hb])
  rw [h1]
  unfold dualCharSum
  rw [sumOverWeight_swap_sumInt]
  rw [sumInt_congr (fun β => sumOverWeight_swap_sumInt 32 k _)]
  have hkraw : ∀ β γ : Fin 32,
      sumOverWeight 32 k (fun b =>
        boolChar b (dualEBCHCodeword β γ false) + boolChar b (dualEBCHCodeword β γ true)) =
      krawtchouk k (dualEBCHWt β γ false) 32 + krawtchouk k (dualEBCHWt β γ true) 32 := by
    intro β γ
    rw [sumOverWeight_add, sumOverWeight_boolChar, sumOverWeight_boolChar]; rfl
  rw [sumInt_congr (fun β => sumInt_congr (fun γ => hkraw β γ))]
  have hbeta_nz : ∀ β : Fin 32, β.val ≠ 0 →
      sumInt (fun γ : Fin 32 =>
        krawtchouk k (dualEBCHWt β γ false) 32 + krawtchouk k (dualEBCHWt β γ true) 32) =
      16 * krawtchouk k 12 32 + 32 * krawtchouk k 16 32 + 16 * krawtchouk k 20 32 := by
    intro β hβ
    obtain ⟨hαR, hαL, _⟩ := gf32_cube_bijection β hβ
    let α := gf32CubeRoot β
    let αInv := gf32Inv α
    rw [sumInt_congr (fun γ => by rw [dualEBCHWt_scale β γ false hβ, dualEBCHWt_scale β γ true hβ])]
    have hbij := sumInt_comp_bijective
      (fun γ : Fin 32 =>
        krawtchouk k (dualEBCHWt ⟨1, by decide⟩ γ false) 32 +
          krawtchouk k (dualEBCHWt ⟨1, by decide⟩ γ true) 32)
      (fun γ => gf32Mul γ αInv) (fun δ => gf32Mul δ α)
      (fun γ => by rw [gf32Mul_assoc, hαL, gf32Mul_comm, gf32Mul_one_left])
      (fun δ => by rw [gf32Mul_assoc, hαR, gf32Mul_comm, gf32Mul_one_left])
    rw [hbij, sumInt_add]
    rw [sumInt_three_vals (fun γ => dualEBCHWt ⟨1, by decide⟩ γ false) (fun j => krawtchouk k j 32)
          12 16 20 (by decide) (by decide) (by decide) (fun γ => dualEBCHWt_one_vals γ false),
        sumInt_three_vals (fun γ => dualEBCHWt ⟨1, by decide⟩ γ true) (fun j => krawtchouk k j 32)
          12 16 20 (by decide) (by decide) (by decide) (fun γ => dualEBCHWt_one_vals γ true)]
    have hc := dualEBCH_counts_one
    simp only [countDualWtForBetaC_eq_boolWt] at hc
    have hc12 : (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ false == 12) : Int) +
        (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ true == 12) : Int) = 16 := by omega
    have hc16 : (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ false == 16) : Int) +
        (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ true == 16) : Int) = 32 := by omega
    have hc20 : (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ false == 20) : Int) +
        (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ true == 20) : Int) = 16 := by omega
    calc ((boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ false == 12) : Int) * krawtchouk k 12 32 +
            (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ false == 16) : Int) * krawtchouk k 16 32 +
            (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ false == 20) : Int) * krawtchouk k 20 32) +
          ((boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ true == 12) : Int) * krawtchouk k 12 32 +
            (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ true == 16) : Int) * krawtchouk k 16 32 +
            (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ true == 20) : Int) * krawtchouk k 20 32)
        = ((boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ false == 12) : Int) +
            (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ true == 12) : Int)) * krawtchouk k 12 32 +
          ((boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ false == 16) : Int) +
            (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ true == 16) : Int)) * krawtchouk k 16 32 +
          ((boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ false == 20) : Int) +
            (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨1, by decide⟩ γ true == 20) : Int)) * krawtchouk k 20 32 := by
          simp only [Int.add_mul]; omega
      _ = 16 * krawtchouk k 12 32 + 32 * krawtchouk k 16 32 + 16 * krawtchouk k 20 32 := by
          rw [hc12, hc16, hc20]
  have hbeta_0 :
      sumInt (fun γ : Fin 32 =>
        krawtchouk k (dualEBCHWt 0 γ false) 32 + krawtchouk k (dualEBCHWt 0 γ true) 32) =
      1 * krawtchouk k 0 32 + 62 * krawtchouk k 16 32 + 1 * krawtchouk k 32 32 := by
    rw [sumInt_add]
    have h0eq : (0 : Fin 32) = ⟨0, by decide⟩ := rfl
    rw [h0eq]
    rw [sumInt_three_vals (fun γ => dualEBCHWt ⟨0, by decide⟩ γ false) (fun j => krawtchouk k j 32)
          0 16 32 (by decide) (by decide) (by decide) (fun γ => dualEBCHWt_zero_vals γ false),
        sumInt_three_vals (fun γ => dualEBCHWt ⟨0, by decide⟩ γ true) (fun j => krawtchouk k j 32)
          0 16 32 (by decide) (by decide) (by decide) (fun γ => dualEBCHWt_zero_vals γ true)]
    have hc := dualEBCH_counts_zero
    simp only [countDualWtForBetaC_eq_boolWt] at hc
    have hc0 : (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ false == 0) : Int) +
        (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ true == 0) : Int) = 1 := by omega
    have hc16 : (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ false == 16) : Int) +
        (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ true == 16) : Int) = 62 := by omega
    have hc32 : (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ false == 32) : Int) +
        (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ true == 32) : Int) = 1 := by omega
    calc ((boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ false == 0) : Int) * krawtchouk k 0 32 +
            (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ false == 16) : Int) * krawtchouk k 16 32 +
            (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ false == 32) : Int) * krawtchouk k 32 32) +
          ((boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ true == 0) : Int) * krawtchouk k 0 32 +
            (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ true == 16) : Int) * krawtchouk k 16 32 +
            (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ true == 32) : Int) * krawtchouk k 32 32)
        = ((boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ false == 0) : Int) +
            (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ true == 0) : Int)) * krawtchouk k 0 32 +
          ((boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ false == 16) : Int) +
            (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ true == 16) : Int)) * krawtchouk k 16 32 +
          ((boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ false == 32) : Int) +
            (boolWt (fun γ : Fin 32 => dualEBCHWt ⟨0, by decide⟩ γ true == 32) : Int)) * krawtchouk k 32 32 := by
          simp only [Int.add_mul]; omega
      _ = 1 * krawtchouk k 0 32 + 62 * krawtchouk k 16 32 + 1 * krawtchouk k 32 32 := by
          rw [hc0, hc16, hc32]
  change sumInt (fun γ : Fin 32 =>
      krawtchouk k (dualEBCHWt 0 γ false) 32 + krawtchouk k (dualEBCHWt 0 γ true) 32) +
    sumInt (fun β : Fin 31 => sumInt (fun γ : Fin 32 =>
      krawtchouk k (dualEBCHWt β.succ γ false) 32 + krawtchouk k (dualEBCHWt β.succ γ true) 32)) =
    macWilliamsEBCHNum k
  rw [hbeta_0, sumInt_congr (fun β : Fin 31 => hbeta_nz β.succ (Nat.succ_ne_zero β.val)),
      sumInt_const (n := 31)]
  unfold macWilliamsEBCHNum; omega

/-! #### Algebraic Gaussian-Integer Proof of `ebchTotalCount = 2^21` & `ebchMod4Count = 1,081,344` -/

private theorem sumWeightWeighted_succ (n : Nat) (w : Nat → Int) (f : (Fin (n + 1) → Bool) → Int) :
    sumInt (fun k : Fin (n + 2) => w k.val * sumOverWeight (n + 1) k.val f) =
      sumInt (fun k : Fin (n + 1) => w k.val * sumOverWeight n k.val (fun g => f (boolCons false g))) +
      sumInt (fun k : Fin (n + 1) => w (k.val + 1) * sumOverWeight n k.val (fun g => f (boolCons true g))) := by
  have hsplit : sumInt (fun k : Fin (n + 2) => w k.val * sumOverWeight (n + 1) k.val f) =
      sumInt (fun k : Fin (n + 2) =>
        w k.val * sumOverWeight n k.val (fun g => f (boolCons false g))) +
      sumInt (fun k : Fin (n + 2) =>
        w k.val * match k.val with
                  | 0 => 0
                  | k' + 1 => sumOverWeight n k' (fun g => f (boolCons true g))) := by
    rw [← sumInt_add]
    exact sumInt_congr (fun k => by simp only [sumOverWeight]; grind)
  rw [hsplit]
  have h1 : sumInt (fun k : Fin (n + 2) =>
        w k.val * sumOverWeight n k.val (fun g => f (boolCons false g))) =
      sumInt (fun k : Fin (n + 1) =>
        w k.val * sumOverWeight n k.val (fun g => f (boolCons false g))) := by
    rw [sumInt_snoc]
    have hlast : sumOverWeight n (n + 1) (fun g => f (boolCons false g)) = 0 :=
      sumOverWeight_zero_of_lt n (n + 1) _ (Nat.lt_succ_self n)
    change sumInt (fun k : Fin (n + 1) =>
      w k.val * sumOverWeight n k.val (fun g => f (boolCons false g))) +
      w (n + 1) * sumOverWeight n (n + 1) (fun g => f (boolCons false g)) = _
    rw [hlast]; omega
  have h2 : sumInt (fun k : Fin (n + 2) =>
        w k.val * match k.val with
                  | 0 => 0
                  | k' + 1 => sumOverWeight n k' (fun g => f (boolCons true g))) =
      sumInt (fun k : Fin (n + 1) =>
        w (k.val + 1) * sumOverWeight n k.val (fun g => f (boolCons true g))) := by
    change w 0 * 0 + sumInt (fun k : Fin (n + 1) =>
      w (k.val + 1) * sumOverWeight n k.val (fun g => f (boolCons true g))) = _
    omega
  rw [h1, h2]

private theorem sumOverWeight_total_boolChar : (n : Nat) → (v : Fin n → Bool) →
    sumInt (fun k : Fin (n + 1) => sumOverWeight n k.val (fun b => boolChar b v)) =
      if boolWt v = 0 then (2 ^ n : Int) else 0
  | 0, _ => by simp [sumInt, sumOverWeight, boolChar, boolWt]
  | n + 1, v => by
      have hv_eta : v = boolCons (v 0) (fun i => v i.succ) := (boolCons_eta v).symm
      have hv_wt : boolWt v = (if v 0 then 1 else 0) + boolWt (fun i => v i.succ) := rfl
      have hstep := sumWeightWeighted_succ n (fun _ => (1 : Int)) (fun b => boolChar b v)
      simp only [Int.one_mul] at hstep
      rw [hstep]
      have h1 : sumInt (fun k : Fin (n + 1) =>
            sumOverWeight n k.val (fun g => boolChar (boolCons false g) v)) =
          if boolWt (fun i => v i.succ) = 0 then (2 ^ n : Int) else 0 := by
        have hc : ∀ g : Fin n → Bool, boolChar (boolCons false g) v = boolChar g (fun i => v i.succ) := by
          intro g
          have hstep := congrArg (boolChar (boolCons false g)) hv_eta
          rw [hstep, boolChar_cons]; simp
        rw [sumInt_congr (fun k => sumOverWeight_congr n k.val hc)]
        exact sumOverWeight_total_boolChar n (fun i => v i.succ)
      rw [h1]
      rcases Bool.eq_false_or_eq_true (v 0) with h0 | h0
      · have h2 : sumInt (fun k : Fin (n + 1) =>
              sumOverWeight n k.val (fun g => boolChar (boolCons true g) v)) =
            -(if boolWt (fun i => v i.succ) = 0 then (2 ^ n : Int) else 0) := by
          have hc : ∀ g : Fin n → Bool, boolChar (boolCons true g) v =
              (-1) * boolChar g (fun i => v i.succ) := by
            intro g
            have hstep := congrArg (boolChar (boolCons true g)) hv_eta
            rw [hstep, boolChar_cons, h0]; simp
          have hmul : ∀ k : Fin (n + 1),
              sumOverWeight n k.val (fun g => boolChar (boolCons true g) v) =
                (-1) * sumOverWeight n k.val (fun g => boolChar g (fun i => v i.succ)) := fun k => by
            rw [sumOverWeight_congr n k.val hc, sumOverWeight_mul_left]
          rw [sumInt_congr hmul, sumInt_mul_left, sumOverWeight_total_boolChar n (fun i => v i.succ)]
          omega
        rw [h2, hv_wt]
        simp only [h0, ↓reduceIte]
        have hne : ¬ (1 + boolWt (fun i => v i.succ) = 0) := by omega
        simp only [hne, ↓reduceIte]; omega
      · have h2 : sumInt (fun k : Fin (n + 1) =>
              sumOverWeight n k.val (fun g => boolChar (boolCons true g) v)) =
            if boolWt (fun i => v i.succ) = 0 then (2 ^ n : Int) else 0 := by
          have hc : ∀ g : Fin n → Bool, boolChar (boolCons true g) v = boolChar g (fun i => v i.succ) := by
            intro g
            have hstep := congrArg (boolChar (boolCons true g)) hv_eta
            rw [hstep, boolChar_cons, h0]; simp
          rw [sumInt_congr (fun k => sumOverWeight_congr n k.val hc)]
          exact sumOverWeight_total_boolChar n (fun i => v i.succ)
        rw [h2, hv_wt]
        simp only [h0, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
        split
        · have hpow : (2 : Int) ^ (n + 1) = (2 : Int) ^ n + (2 : Int) ^ n := by
            rw [Int.pow_succ]; omega
          exact hpow.symm
        · rfl

private def cos4 (k : Nat) : Int :=
  match k % 4 with
  | 0 => 1
  | 2 => -1
  | _ => 0

private def sin4 (k : Nat) : Int :=
  match k % 4 with
  | 1 => 1
  | 3 => -1
  | _ => 0

private theorem cos4_succ (k : Nat) : cos4 (k + 1) = -sin4 k := by
  unfold cos4 sin4
  have h : k % 4 = 0 ∨ k % 4 = 1 ∨ k % 4 = 2 ∨ k % 4 = 3 := by omega
  rcases h with h | h | h | h
  · have h1 : (k + 1) % 4 = 1 := by omega
    rw [h, h1]; rfl
  · have h1 : (k + 1) % 4 = 2 := by omega
    rw [h, h1]; rfl
  · have h1 : (k + 1) % 4 = 3 := by omega
    rw [h, h1]; rfl
  · have h1 : (k + 1) % 4 = 0 := by omega
    rw [h, h1]; rfl

private theorem sin4_succ (k : Nat) : sin4 (k + 1) = cos4 k := by
  unfold cos4 sin4
  have h : k % 4 = 0 ∨ k % 4 = 1 ∨ k % 4 = 2 ∨ k % 4 = 3 := by omega
  rcases h with h | h | h | h
  · have h1 : (k + 1) % 4 = 1 := by omega
    rw [h, h1]; rfl
  · have h1 : (k + 1) % 4 = 2 := by omega
    rw [h, h1]; rfl
  · have h1 : (k + 1) % 4 = 3 := by omega
    rw [h, h1]; rfl
  · have h1 : (k + 1) % 4 = 0 := by omega
    rw [h, h1]; rfl

private def gaussPow1i (a b : Nat) : Int × Int :=
  match a with
  | 0 =>
    match b with
    | 0 => (1, 0)
    | b' + 1 => let p := gaussPow1i 0 b'; (p.1 + p.2, p.2 - p.1)
  | a' + 1 => let p := gaussPow1i a' b; (p.1 - p.2, p.2 + p.1)

private theorem gaussPow1i_succ_right : ∀ (a b : Nat),
    gaussPow1i a (b + 1) = let p := gaussPow1i a b; (p.1 + p.2, p.2 - p.1)
  | 0, _ => by simp [gaussPow1i]
  | a + 1, b => by
      simp only [gaussPow1i, gaussPow1i_succ_right a b]
      apply Prod.ext <;> omega

private theorem gaussPow1i_add4_left (a b : Nat) :
    gaussPow1i (a + 4) b = (-4 * (gaussPow1i a b).1, -4 * (gaussPow1i a b).2) := by
  simp only [gaussPow1i]; apply Prod.ext <;> omega

private theorem gaussPow1i_add4_right (a b : Nat) :
    gaussPow1i a (b + 4) = (-4 * (gaussPow1i a b).1, -4 * (gaussPow1i a b).2) := by
  simp only [gaussPow1i_succ_right]; apply Prod.ext <;> omega

private theorem sumOverWeight_cosSin_boolChar : (n : Nat) → (v : Fin n → Bool) →
    sumInt (fun k : Fin (n + 1) => cos4 k.val * sumOverWeight n k.val (fun b => boolChar b v)) =
      (gaussPow1i (n - boolWt v) (boolWt v)).1 ∧
    sumInt (fun k : Fin (n + 1) => sin4 k.val * sumOverWeight n k.val (fun b => boolChar b v)) =
      (gaussPow1i (n - boolWt v) (boolWt v)).2
  | 0, _ => by simp [sumInt, sumOverWeight, boolChar, boolWt, cos4, sin4, gaussPow1i]
  | n + 1, v => by
      have hv_eta : v = boolCons (v 0) (fun i => v i.succ) := (boolCons_eta v).symm
      have hv_wt : boolWt v = (if v 0 then 1 else 0) + boolWt (fun i => v i.succ) := rfl
      have hjn : boolWt (fun i => v i.succ) ≤ n := boolWt_le_n _
      have ih := sumOverWeight_cosSin_boolChar n (fun i => v i.succ)
      have hc := sumWeightWeighted_succ n cos4 (fun b => boolChar b v)
      have hs := sumWeightWeighted_succ n sin4 (fun b => boolChar b v)
      have hf_eq : ∀ g : Fin n → Bool, boolChar (boolCons false g) v = boolChar g (fun i => v i.succ) := by
        intro g
        have hstep := congrArg (boolChar (boolCons false g)) hv_eta
        rw [hstep, boolChar_cons]; simp
      have hc1 : sumInt (fun k : Fin (n + 1) =>
            cos4 k.val * sumOverWeight n k.val (fun g => boolChar (boolCons false g) v)) =
          (gaussPow1i (n - boolWt (fun i => v i.succ)) (boolWt (fun i => v i.succ))).1 := by
        rw [sumInt_congr (fun k => by rw [sumOverWeight_congr n k.val hf_eq])]; exact ih.1
      have hs1 : sumInt (fun k : Fin (n + 1) =>
            sin4 k.val * sumOverWeight n k.val (fun g => boolChar (boolCons false g) v)) =
          (gaussPow1i (n - boolWt (fun i => v i.succ)) (boolWt (fun i => v i.succ))).2 := by
        rw [sumInt_congr (fun k => by rw [sumOverWeight_congr n k.val hf_eq])]; exact ih.2
      rcases Bool.eq_false_or_eq_true (v 0) with h0 | h0
      · have ht_eq : ∀ g : Fin n → Bool, boolChar (boolCons true g) v =
            (-1) * boolChar g (fun i => v i.succ) := by
          intro g
          have hstep := congrArg (boolChar (boolCons true g)) hv_eta
          rw [hstep, boolChar_cons, h0]; simp
        have hc2 : sumInt (fun k : Fin (n + 1) =>
              cos4 (k.val + 1) * sumOverWeight n k.val (fun g => boolChar (boolCons true g) v)) =
            (gaussPow1i (n - boolWt (fun i => v i.succ)) (boolWt (fun i => v i.succ))).2 := by
          have hterm : ∀ k : Fin (n + 1),
              cos4 (k.val + 1) * sumOverWeight n k.val (fun g => boolChar (boolCons true g) v) =
                sin4 k.val * sumOverWeight n k.val (fun g => boolChar g (fun i => v i.succ)) := fun k => by
            rw [cos4_succ, sumOverWeight_congr n k.val ht_eq, sumOverWeight_mul_left]; grind
          rw [sumInt_congr hterm]; exact ih.2
        have hs2 : sumInt (fun k : Fin (n + 1) =>
              sin4 (k.val + 1) * sumOverWeight n k.val (fun g => boolChar (boolCons true g) v)) =
            -(gaussPow1i (n - boolWt (fun i => v i.succ)) (boolWt (fun i => v i.succ))).1 := by
          have hterm : ∀ k : Fin (n + 1),
              sin4 (k.val + 1) * sumOverWeight n k.val (fun g => boolChar (boolCons true g) v) =
                -(cos4 k.val * sumOverWeight n k.val (fun g => boolChar g (fun i => v i.succ))) := fun k => by
            rw [sin4_succ, sumOverWeight_congr n k.val ht_eq, sumOverWeight_mul_left]; grind
          rw [sumInt_congr hterm, sumInt_neg, ih.1]
        rw [hc, hs, hc1, hc2, hs1, hs2, hv_wt]
        simp only [h0, ↓reduceIte]
        have hsub : (n + 1) - (1 + boolWt (fun i => v i.succ)) = n - boolWt (fun i => v i.succ) := by omega
        have hadd : 1 + boolWt (fun i => v i.succ) = boolWt (fun i => v i.succ) + 1 := by omega
        rw [hsub, hadd, gaussPow1i_succ_right]; dsimp only; constructor <;> omega
      · have ht_eq : ∀ g : Fin n → Bool, boolChar (boolCons true g) v = boolChar g (fun i => v i.succ) := by
          intro g
          have hstep := congrArg (boolChar (boolCons true g)) hv_eta
          rw [hstep, boolChar_cons, h0]; simp
        have hc2 : sumInt (fun k : Fin (n + 1) =>
              cos4 (k.val + 1) * sumOverWeight n k.val (fun g => boolChar (boolCons true g) v)) =
            -(gaussPow1i (n - boolWt (fun i => v i.succ)) (boolWt (fun i => v i.succ))).2 := by
          have hterm : ∀ k : Fin (n + 1),
              cos4 (k.val + 1) * sumOverWeight n k.val (fun g => boolChar (boolCons true g) v) =
                -(sin4 k.val * sumOverWeight n k.val (fun g => boolChar g (fun i => v i.succ))) := fun k => by
            rw [cos4_succ, sumOverWeight_congr n k.val ht_eq]; exact Int.neg_mul _ _
          rw [sumInt_congr hterm, sumInt_neg, ih.2]
        have hs2 : sumInt (fun k : Fin (n + 1) =>
              sin4 (k.val + 1) * sumOverWeight n k.val (fun g => boolChar (boolCons true g) v)) =
            (gaussPow1i (n - boolWt (fun i => v i.succ)) (boolWt (fun i => v i.succ))).1 := by
          rw [sumInt_congr (fun k => by rw [sin4_succ, sumOverWeight_congr n k.val ht_eq])]
          exact ih.1
        rw [hc, hs, hc1, hc2, hs1, hs2, hv_wt]
        simp only [h0, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
        have hsub : (n + 1) - boolWt (fun i => v i.succ) = (n - boolWt (fun i => v i.succ)) + 1 := by omega
        have hsucc : ∀ a b : Nat, gaussPow1i (a + 1) b =
            ((gaussPow1i a b).1 - (gaussPow1i a b).2, (gaussPow1i a b).2 + (gaussPow1i a b).1) :=
          fun _ _ => by simp only [gaussPow1i]
        rw [hsub, hsucc]; constructor <;> omega

private theorem gaussPow1i_32_mod4 (j : Nat) (hj : j ≤ 32) (h4 : j % 4 = 0) :
    (gaussPow1i (32 - j) j).1 = 65536 := by
  have hmul : ∀ p q : Nat, gaussPow1i (4 * p) (4 * q) = ((-4 : Int) ^ (p + q), 0) := by
    intro p
    induction p with
    | zero =>
        intro q
        induction q with
        | zero => simp [gaussPow1i]
        | succ q' ihq =>
            have h4q : 4 * (q' + 1) = 4 * q' + 4 := by omega
            rw [h4q, gaussPow1i_add4_right, ihq]
            apply Prod.ext
            · simp only [Nat.zero_add, Int.pow_succ]; grind
            · simp
    | succ p' ihp =>
        intro q
        have h4p : 4 * (p' + 1) = 4 * p' + 4 := by omega
        rw [h4p, gaussPow1i_add4_left, ihp q]
        apply Prod.ext
        · have heq : p' + 1 + q = (p' + q) + 1 := by omega
          rw [heq, Int.pow_succ]; grind
        · simp
  have h32 : 32 - j = 4 * (8 - j / 4) := by omega
  have hj4 : j = 4 * (j / 4) := by omega
  have h1 := hmul (8 - j / 4) (j / 4)
  rw [← h32, ← hj4] at h1
  rw [h1]
  have hsum : 8 - j / 4 + j / 4 = 8 := by omega
  rw [hsum]; decide

private theorem inEBCH_even (b : Fin 32 → Bool) (hb : inEBCH b) : boolWt b % 2 = 0 := by
  have h1 := hb 0 0 true
  have hconst : ∀ x : Fin 32, dualEBCHCodeword 0 0 true x = true := by
    intro x
    rw [dualEBCHCodeword_eq_fast, gf32Mul_eq_fast, gf32Mul_eq_fast]
    have hm0 : ∀ y : Fin 32, gf32MulFast 0 y = 0 := fun _ => rfl
    rw [hm0, hm0]; rfl
  have heq : (fun x : Fin 32 => b x && dualEBCHCodeword 0 0 true x) = b := by
    funext x; rw [hconst x]; simp
  rw [heq] at h1
  exact h1

private theorem ebchWeightCount_odd_zero (k : Nat) (hodd : k % 2 = 1) :
    ebchWeightCount k = 0 := by
  have h0 : ∀ (n k : Nat) (f : (Fin n → Bool) → Int),
      (∀ b : Fin n → Bool, boolWt b = k → f b = 0) → sumOverWeight n k f = 0 := by
    intro n
    induction n with
    | zero =>
        intro k f hf
        cases k with
        | zero => exact hf (fun i => Fin.elim0 i) rfl
        | succ _ => rfl
    | succ n' ih =>
        intro k f hf
        simp only [sumOverWeight]
        have h1 : sumOverWeight n' k (fun g => f (boolCons false g)) = 0 :=
          ih k _ (fun g hg => hf (boolCons false g) (by change 0 + boolWt g = k; omega))
        rw [h1]
        cases k with
        | zero => rfl
        | succ k' =>
            dsimp only
            have h2 : sumOverWeight n' k' (fun g => f (boolCons true g)) = 0 :=
              ih k' _ (fun g hg => hf (boolCons true g) (by change 1 + boolWt g = k' + 1; omega))
            rw [h2]; rfl
  unfold ebchWeightCount
  apply h0 32 k
  intro b hwt
  by_cases hb : inEBCH b
  · exfalso; have hev := inEBCH_even b hb; omega
  · simp [hb]

private theorem ebchTotalCount_eq : ebchTotalCount = (2 ^ 21 : Int) := by
  have h2048 : 2048 * ebchTotalCount = (2 ^ 32 : Int) := by
    unfold ebchTotalCount
    rw [← sumInt_mul_left]
    have hstep1 : ∀ k : Fin 33, 2048 * ebchWeightCount k.val =
        sumInt (fun β : Fin 32 => sumInt (fun γ : Fin 32 =>
          sumOverWeight 32 k.val (fun b => boolChar b (dualEBCHCodeword β γ false)) +
          sumOverWeight 32 k.val (fun b => boolChar b (dualEBCHCodeword β γ true)))) := by
      intro k
      unfold ebchWeightCount
      rw [← sumOverWeight_mul_left]
      have hd : sumOverWeight 32 k.val (fun b => 2048 * @ite Int (inEBCH b) (Classical.propDecidable _) 1 0) =
          sumOverWeight 32 k.val dualCharSum :=
        sumOverWeight_congr 32 k.val (fun b => by
          rw [dualCharSum_eq]; by_cases hb : inEBCH b <;> simp [hb])
      rw [hd]; unfold dualCharSum
      rw [sumOverWeight_swap_sumInt]
      apply sumInt_congr; intro β
      rw [sumOverWeight_swap_sumInt]
      apply sumInt_congr; intro γ
      exact sumOverWeight_add 32 k.val _ _
    rw [sumInt_congr hstep1]
    have hswap : ∀ {m1 m2 : Nat} (F : Fin m1 → Fin m2 → Int),
        sumInt (fun i => sumInt (fun j => F i j)) = sumInt (fun j => sumInt (fun i => F i j)) := by
      intro m1
      induction m1 with
      | zero =>
          intro m2 _; simp only [sumInt]
          rw [sumInt_congr (fun _ => rfl), sumInt_const]; simp
      | succ m1' ih =>
          intro m2 F; simp only [sumInt]
          rw [ih (fun i j => F i.succ j), ← sumInt_add]
    rw [hswap]
    have hstep2 : ∀ β : Fin 32,
        sumInt (fun k : Fin 33 => sumInt (fun γ : Fin 32 =>
          sumOverWeight 32 k.val (fun b => boolChar b (dualEBCHCodeword β γ false)) +
          sumOverWeight 32 k.val (fun b => boolChar b (dualEBCHCodeword β γ true)))) =
        sumInt (fun γ : Fin 32 =>
          (if dualEBCHWt β γ false = 0 then (2 ^ 32 : Int) else 0) +
          (if dualEBCHWt β γ true = 0 then (2 ^ 32 : Int) else 0)) := by
      intro β
      rw [hswap]
      apply sumInt_congr; intro γ
      rw [sumInt_add, sumOverWeight_total_boolChar, sumOverWeight_total_boolChar]; rfl
    rw [sumInt_congr hstep2]
    have hβ_nz : ∀ β : Fin 32, β.val ≠ 0 →
        sumInt (fun γ : Fin 32 =>
          (if dualEBCHWt β γ false = 0 then (2 ^ 32 : Int) else 0) +
          (if dualEBCHWt β γ true = 0 then (2 ^ 32 : Int) else 0)) = 0 := by
      intro β hβ
      have hz : ∀ γ : Fin 32,
          (if dualEBCHWt β γ false = 0 then (2 ^ 32 : Int) else 0) +
          (if dualEBCHWt β γ true = 0 then (2 ^ 32 : Int) else 0) = 0 := by
        intro γ
        have h1 : dualEBCHWt β γ false ≠ 0 := by
          rw [dualEBCHWt_scale β γ false hβ, dualEBCHWt_one_eq_fast]
          exact dualEBCHWtOneFast_ne_zero _ false
        have h2 : dualEBCHWt β γ true ≠ 0 := by
          rw [dualEBCHWt_scale β γ true hβ, dualEBCHWt_one_eq_fast]
          exact dualEBCHWtOneFast_ne_zero _ true
        simp only [h1, h2, ↓reduceIte]; rfl
      rw [sumInt_congr hz, sumInt_const]; decide
    have hβ_0 :
        sumInt (fun γ : Fin 32 =>
          (if dualEBCHWt 0 γ false = 0 then (2 ^ 32 : Int) else 0) +
          (if dualEBCHWt 0 γ true = 0 then (2 ^ 32 : Int) else 0)) = (2 ^ 32 : Int) := by
      rw [sumInt_add]
      have hf : sumInt (fun γ : Fin 32 => if dualEBCHWt 0 γ false = 0 then (2 ^ 32 : Int) else 0) =
          (2 ^ 32 : Int) := by
        change (if dualEBCHWt 0 0 false = 0 then (2 ^ 32 : Int) else 0) +
          sumInt (fun γ : Fin 31 => if dualEBCHWt 0 γ.succ false = 0 then (2 ^ 32 : Int) else 0) = _
        have h00 : dualEBCHWt 0 0 false = 0 := by
          change dualEBCHWt ⟨0, by decide⟩ ⟨0, by decide⟩ false = 0
          rw [dualEBCHWt_zero_eq_fast]; decide
        have hnz : ∀ γ : Fin 31, (if dualEBCHWt 0 γ.succ false = 0 then (2 ^ 32 : Int) else 0) = 0 := by
          intro γ
          have hne : dualEBCHWt 0 γ.succ false ≠ 0 := fun h => by
            change dualEBCHWt ⟨0, by decide⟩ γ.succ false = 0 at h
            rw [dualEBCHWt_zero_eq_fast] at h
            have h0 := (dualEBCHWtZeroFast_eq_zero γ.succ false h).1
            have hv : γ.succ.val = 0 := congrArg Fin.val h0
            have hs : γ.succ.val = γ.val + 1 := rfl
            omega
          simp only [hne, ↓reduceIte]
        simp only [h00, ↓reduceIte]
        rw [sumInt_congr hnz, sumInt_const]; omega
      have ht : sumInt (fun γ : Fin 32 => if dualEBCHWt 0 γ true = 0 then (2 ^ 32 : Int) else 0) = 0 := by
        have hnz : ∀ γ : Fin 32, (if dualEBCHWt 0 γ true = 0 then (2 ^ 32 : Int) else 0) = 0 := by
          intro γ
          have hne : dualEBCHWt 0 γ true ≠ 0 := fun h => by
            change dualEBCHWt ⟨0, by decide⟩ γ true = 0 at h
            rw [dualEBCHWt_zero_eq_fast] at h
            have h0 := (dualEBCHWtZeroFast_eq_zero γ true h).2
            cases h0
          simp only [hne, ↓reduceIte]
        rw [sumInt_congr hnz, sumInt_const]; decide
      omega
    change sumInt (fun γ : Fin 32 =>
        (if dualEBCHWt 0 γ false = 0 then (2 ^ 32 : Int) else 0) +
        (if dualEBCHWt 0 γ true = 0 then (2 ^ 32 : Int) else 0)) +
      sumInt (fun β : Fin 31 => sumInt (fun γ : Fin 32 =>
        (if dualEBCHWt β.succ γ false = 0 then (2 ^ 32 : Int) else 0) +
        (if dualEBCHWt β.succ γ true = 0 then (2 ^ 32 : Int) else 0))) = _
    rw [hβ_0, sumInt_congr (fun β : Fin 31 => hβ_nz β.succ (Nat.succ_ne_zero β.val)),
        sumInt_const]; omega
  omega

private theorem ebchMod4Count_eq : ebchMod4Count = ((2 ^ 21 + 2 ^ 16) / 2 : Int) := by
  have hcos : sumInt (fun k : Fin 33 => cos4 k.val * ebchWeightCount k.val) = 65536 := by
    have h2048 : 2048 * sumInt (fun k : Fin 33 => cos4 k.val * ebchWeightCount k.val) =
        2048 * 65536 := by
      rw [← sumInt_mul_left]
      have hstep1 : ∀ k : Fin 33, 2048 * (cos4 k.val * ebchWeightCount k.val) =
          sumInt (fun β : Fin 32 => sumInt (fun γ : Fin 32 =>
            cos4 k.val * sumOverWeight 32 k.val (fun b => boolChar b (dualEBCHCodeword β γ false)) +
            cos4 k.val * sumOverWeight 32 k.val (fun b => boolChar b (dualEBCHCodeword β γ true)))) := by
        intro k
        have hre : 2048 * (cos4 k.val * ebchWeightCount k.val) =
            cos4 k.val * (2048 * ebchWeightCount k.val) := by grind
        rw [hre]; unfold ebchWeightCount
        rw [← sumOverWeight_mul_left]
        have hd : sumOverWeight 32 k.val (fun b => 2048 * @ite Int (inEBCH b) (Classical.propDecidable _) 1 0) =
            sumOverWeight 32 k.val dualCharSum :=
          sumOverWeight_congr 32 k.val (fun b => by
            rw [dualCharSum_eq]; by_cases hb : inEBCH b <;> simp [hb])
        rw [hd]; unfold dualCharSum
        rw [sumOverWeight_swap_sumInt, ← sumInt_mul_left]
        apply sumInt_congr; intro β
        rw [sumOverWeight_swap_sumInt, ← sumInt_mul_left]
        apply sumInt_congr; intro γ
        rw [sumOverWeight_add]; grind
      rw [sumInt_congr hstep1]
      have hswap : ∀ {m1 m2 : Nat} (F : Fin m1 → Fin m2 → Int),
          sumInt (fun i => sumInt (fun j => F i j)) = sumInt (fun j => sumInt (fun i => F i j)) := by
        intro m1
        induction m1 with
        | zero =>
            intro m2 _; simp only [sumInt]
            rw [sumInt_congr (fun _ => rfl), sumInt_const]; simp
        | succ m1' ih =>
            intro m2 F; simp only [sumInt]
            rw [ih (fun i j => F i.succ j), ← sumInt_add]
      rw [hswap]
      have hstep2 : ∀ β : Fin 32,
          sumInt (fun k : Fin 33 => sumInt (fun γ : Fin 32 =>
            cos4 k.val * sumOverWeight 32 k.val (fun b => boolChar b (dualEBCHCodeword β γ false)) +
            cos4 k.val * sumOverWeight 32 k.val (fun b => boolChar b (dualEBCHCodeword β γ true)))) =
          sumInt (fun (_ : Fin 32) => (65536 + 65536 : Int)) := by
        intro β
        rw [hswap]
        apply sumInt_congr; intro γ
        rw [sumInt_add, (sumOverWeight_cosSin_boolChar 32 (dualEBCHCodeword β γ false)).1,
            (sumOverWeight_cosSin_boolChar 32 (dualEBCHCodeword β γ true)).1]
        have hm4 : ∀ c : Bool, dualEBCHWt β γ c % 4 = 0 := fun c => by
          by_cases hβ : β.val = 0
          · have : β = ⟨0, by decide⟩ := Fin.ext hβ
            subst this; exact dualEBCHWt_zero_mod4 γ c
          · rw [dualEBCHWt_scale β γ c hβ]; exact dualEBCHWt_one_mod4 _ c
        rw [gaussPow1i_32_mod4 _ (boolWt_le_n _) (hm4 false),
            gaussPow1i_32_mod4 _ (boolWt_le_n _) (hm4 true)]
      rw [sumInt_congr hstep2, sumInt_congr (fun _ => sumInt_const (n := 32) (65536 + 65536)),
          sumInt_const (n := 32)]
      decide
    omega
  have hsum : ebchTotalCount + sumInt (fun k : Fin 33 => cos4 k.val * ebchWeightCount k.val) =
      2 * ebchMod4Count := by
    unfold ebchTotalCount ebchMod4Count
    rw [← sumInt_add, ← sumInt_mul_left]
    apply sumInt_congr
    intro k
    have h4 : k.val % 4 = 0 ∨ k.val % 4 = 1 ∨ k.val % 4 = 2 ∨ k.val % 4 = 3 := by omega
    rcases h4 with h | h | h | h
    · have hc : cos4 k.val = 1 := by unfold cos4; rw [h]; rfl
      simp only [hc, h, ↓reduceIte]; omega
    · have hc : cos4 k.val = 0 := by unfold cos4; rw [h]; rfl
      have ho : ebchWeightCount k.val = 0 := ebchWeightCount_odd_zero k.val (by omega)
      have hne : k.val % 4 ≠ 0 := by omega
      simp only [hc, ho, hne, ↓reduceIte]; omega
    · have hc : cos4 k.val = -1 := by unfold cos4; rw [h]; rfl
      have hne : k.val % 4 ≠ 0 := by omega
      simp only [hc, hne, ↓reduceIte]; omega
    · have hc : cos4 k.val = 0 := by unfold cos4; rw [h]; rfl
      have ho : ebchWeightCount k.val = 0 := ebchWeightCount_odd_zero k.val (by omega)
      have hne : k.val % 4 ≠ 0 := by omega
      simp only [hc, ho, hne, ↓reduceIte]; omega
  have htot := ebchTotalCount_eq
  omega

/-! #### `paritySignCount` & Exact Coordinate Classification of `L_5` Shells (`norm^2 = 24, 32, < 32`) -/

private theorem paritySignCount_eq : ∀ (k : Nat), 1 ≤ k → ∀ target : Bool,
    paritySignCount k target = 2 ^ (k - 1)
  | 0, hk, _ => by omega
  | 1, _, target => by cases target <;> decide
  | k + 2, _, target => by
      change paritySignCount (k + 1) target + paritySignCount (k + 1) (!target) = 2 ^ (k + 2 - 1)
      rw [paritySignCount_eq (k + 1) (by omega) target,
          paritySignCount_eq (k + 1) (by omega) (!target)]
      have hsub1 : k + 1 - 1 = k := by omega
      have hsub2 : k + 2 - 1 = k + 1 := by omega
      rw [hsub1, hsub2, Nat.pow_succ]; omega

private def l5Coord (h : Bool) (bi : Bool) (zi : Int) : Int :=
  (if h then 1 else 0) + 2 * (if bi then 1 else 0) + 4 * zi

private theorem l5Coord_true_ge_one (bi : Bool) (zi : Int) :
    1 ≤ l5Coord true bi zi * l5Coord true bi zi ∧
    (l5Coord true bi zi * l5Coord true bi zi = 1 ↔ zi = if bi then -1 else 0) := by
  unfold l5Coord
  cases bi
  · simp only [↓reduceIte, Bool.false_eq_true, Int.mul_zero, Int.add_zero]
    have hge : 1 ≤ (1 + 4 * zi) * (1 + 4 * zi) := by
      by_cases hz : zi = 0
      · subst hz; decide
      · by_cases hpos : 1 ≤ zi
        · have : 0 ≤ (4 * zi) * (4 * zi + 2) := Int.mul_nonneg (by omega) (by omega)
          grind
        · have : 0 ≤ (-(4 * zi + 2)) * (-(4 * zi)) := Int.mul_nonneg (by omega) (by omega)
          grind
    refine ⟨hge, ?_⟩
    constructor
    · intro heq
      have hfac : (4 * zi) * (4 * zi + 2) = 0 := by grind
      rcases Int.mul_eq_zero.mp hfac with h1 | h2 <;> omega
    · intro hz; subst hz; rfl
  · simp only [↓reduceIte]
    have hge : 1 ≤ (1 + 2 * 1 + 4 * zi) * (1 + 2 * 1 + 4 * zi) := by
      by_cases hz : zi = -1
      · subst hz; decide
      · by_cases hpos : 0 ≤ zi
        · have : 0 ≤ (4 * zi + 2) * (4 * zi + 4) := Int.mul_nonneg (by omega) (by omega)
          grind
        · have : 0 ≤ (-(4 * zi + 4)) * (-(4 * zi + 2)) := Int.mul_nonneg (by omega) (by omega)
          grind
    refine ⟨hge, ?_⟩
    constructor
    · intro heq
      have hfac : (4 * zi + 2) * (4 * zi + 4) = 0 := by grind
      rcases Int.mul_eq_zero.mp hfac with h1 | h2 <;> omega
    · intro hz; subst hz; rfl

private theorem normSqInt_l5_true : {n : Nat} → (b : Fin n → Bool) → (z : Fin n → Int) →
    (n : Int) ≤ normSqInt (fun i => l5Coord true (b i) (z i)) ∧
    (normSqInt (fun i => l5Coord true (b i) (z i)) = (n : Int) ↔
      ∀ i : Fin n, z i = if b i then -1 else 0)
  | 0, _, _ => ⟨Int.le_refl 0, ⟨fun _ i => Fin.elim0 i, fun _ => rfl⟩⟩
  | n + 1, b, z => by
      simp only [normSqInt]
      have h0 := l5Coord_true_ge_one (b 0) (z 0)
      have ih := normSqInt_l5_true (fun i => b i.succ) (fun i => z i.succ)
      refine ⟨by omega, ?_⟩
      constructor
      · intro heq i
        have hc0 : l5Coord true (b 0) (z 0) * l5Coord true (b 0) (z 0) = 1 := by omega
        have htail : normSqInt (fun j => l5Coord true (b j.succ) (z j.succ)) = (n : Int) := by omega
        match i with
        | ⟨0, _⟩ => exact h0.2.mp hc0
        | ⟨m + 1, hm⟩ => exact ih.2.mp htail ⟨m, Nat.lt_of_succ_lt_succ hm⟩
      · intro hall
        have hc0 := h0.2.mpr (hall 0)
        have htail := ih.2.mpr (fun j => hall j.succ)
        omega

private theorem sumInt_neg_boolWt : {n : Nat} → (b : Fin n → Bool) →
    sumInt (fun i => if b i then (-1 : Int) else 0) = -(boolWt b : Int)
  | 0, _ => rfl
  | _ + 1, b => by
      simp only [sumInt, boolWt, sumInt_neg_boolWt (fun i => b i.succ)]
      rcases Bool.eq_false_or_eq_true (b 0) with h0 | h0 <;> simp [h0] <;> omega

private theorem int_sq_nonneg (a : Int) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Int.mul_nonneg h h
  · have : 0 ≤ (-a) * (-a) := Int.mul_nonneg (by omega) (by omega)
    grind

private theorem l5Coord_false_bounds (bi : Bool) (zi : Int) :
    let c := l5Coord false bi zi
    let base : Int := if bi then 4 else if zi == 0 then 0 else 16
    base ≤ c * c ∧
    (bi = true → zi ≠ 0 → zi ≠ -1 → 36 ≤ c * c) ∧
    (bi = false → zi ≠ 0 → zi ≠ 1 → zi ≠ -1 → 64 ≤ c * c) ∧
    (bi = true → (zi = 0 ∨ zi = -1) → c * c = 4) ∧
    (bi = false → (zi = 0 ∨ zi = 1 ∨ zi = -1) → c * c = base) := by
  dsimp only [l5Coord]
  cases bi
  · simp only [Bool.false_eq_true, ↓reduceIte, Int.mul_zero, Int.add_zero, Int.zero_add]
    refine ⟨?_, (fun h => by cases h), ?_, (fun h => by cases h), ?_⟩
    · by_cases hz : zi = 0
      · subst hz; decide
      · have hbf : (zi == 0) = false := beq_false_of_ne hz
        rw [hbf]; simp only [Bool.false_eq_true, ↓reduceIte]
        have hsq : 1 ≤ zi * zi := by
          by_cases hp : 1 ≤ zi
          · have : 0 ≤ (zi - 1) * (zi + 1) := Int.mul_nonneg (by omega) (by omega); grind
          · have : 0 ≤ (-zi - 1) * (-zi + 1) := Int.mul_nonneg (by omega) (by omega); grind
        grind
    · intro _ hz0 hz1 hzm1
      have hsq : 4 ≤ zi * zi := by
        by_cases hp : 2 ≤ zi
        · have : 0 ≤ (zi - 2) * (zi + 2) := Int.mul_nonneg (by omega) (by omega); grind
        · have hle : zi ≤ -2 := by omega
          have : 0 ≤ (-zi - 2) * (-zi + 2) := Int.mul_nonneg (by omega) (by omega); grind
      grind
    · intro _ hcases
      rcases hcases with rfl | rfl | rfl <;> decide
  · simp only [Bool.false_eq_true, ↓reduceIte, Int.zero_add, Int.mul_one]
    refine ⟨?_, ?_, (fun h => by cases h), ?_, (fun h => by cases h)⟩
    · by_cases h0 : zi = 0 ∨ zi = -1
      · rcases h0 with rfl | rfl <;> decide
      · by_cases hp : 1 ≤ zi
        · have : 0 ≤ (4 * zi) * (4 * zi + 4) := Int.mul_nonneg (by omega) (by omega); grind
        · have hle : zi ≤ -2 := by omega
          have : 0 ≤ (-(4 * zi + 4)) * (-(4 * zi)) := Int.mul_nonneg (by omega) (by omega); grind
    · intro _ hz0 hzm1
      by_cases hp : 1 ≤ zi
      · have : 0 ≤ (4 * zi - 4) * (4 * zi + 8) := Int.mul_nonneg (by omega) (by omega); grind
      · have hle : zi ≤ -2 := by omega
        have : 0 ≤ (-(4 * zi + 8)) * (-(4 * zi - 4)) := Int.mul_nonneg (by omega) (by omega); grind
    · intro _ hcases
      rcases hcases with rfl | rfl <;> decide

private theorem normSqInt_l5_false : {n : Nat} → (b : Fin n → Bool) → (z : Fin n → Int) →
    4 * (boolWt b : Int) + 16 * (boolWt (fun i => !(b i) && !(z i == 0)) : Int) ≤
      normSqInt (fun i => l5Coord false (b i) (z i)) ∧
    (normSqInt (fun i => l5Coord false (b i) (z i)) ≤ 32 →
      (∀ i : Fin n, (b i = true → z i = 0 ∨ z i = -1) ∧
                    (b i = false → z i = 0 ∨ z i = 1 ∨ z i = -1)) ∧
      normSqInt (fun i => l5Coord false (b i) (z i)) =
        4 * (boolWt b : Int) + 16 * (boolWt (fun i => !(b i) && !(z i == 0)) : Int))
  | 0, _, _ => ⟨by simp [boolWt, normSqInt], fun _ => ⟨fun i => Fin.elim0 i, by simp [boolWt, normSqInt]⟩⟩
  | n + 1, b, z => by
      simp only [normSqInt, boolWt]
      have h0 := l5Coord_false_bounds (b 0) (z 0)
      have ih := normSqInt_l5_false (fun i => b i.succ) (fun i => z i.succ)
      have hbase_eq : (if b 0 = true then (4 : Int) else if (z 0 == 0) = true then 0 else 16) =
          4 * ((if b 0 = true then 1 else 0 : Nat) : Int) +
          16 * ((if (!(b 0) && !(z 0 == 0)) = true then 1 else 0 : Nat) : Int) := by
        rcases Bool.eq_false_or_eq_true (b 0) with hb | hb <;>
          rcases Bool.eq_false_or_eq_true (z 0 == 0) with hz | hz <;> simp [hb, hz]
      have hle : 4 * (((if b 0 = true then 1 else 0) + boolWt (fun i => b i.succ) : Nat) : Int) +
          16 * (((if (!(b 0) && !(z 0 == 0)) = true then 1 else 0) +
            boolWt (fun i => !(b i.succ) && !(z i.succ == 0)) : Nat) : Int) ≤
          l5Coord false (b 0) (z 0) * l5Coord false (b 0) (z 0) +
            normSqInt (fun i => l5Coord false (b i.succ) (z i.succ)) := by
        have h0' := h0.1; have ih' := ih.1; omega
      refine ⟨hle, fun h32 => ?_⟩
      have htail_nn : 0 ≤ normSqInt (fun i => l5Coord false (b i.succ) (z i.succ)) := by
        have := ih.1; omega
      have h0_nn : 0 ≤ l5Coord false (b 0) (z 0) * l5Coord false (b 0) (z 0) :=
        int_sq_nonneg _
      have h0_le32 : l5Coord false (b 0) (z 0) * l5Coord false (b 0) (z 0) ≤ 32 := by omega
      have htail_le32 : normSqInt (fun i => l5Coord false (b i.succ) (z i.succ)) ≤ 32 := by omega
      obtain ⟨htail_c, htail_eq⟩ := ih.2 htail_le32
      have h0_c : (b 0 = true → z 0 = 0 ∨ z 0 = -1) ∧
          (b 0 = false → z 0 = 0 ∨ z 0 = 1 ∨ z 0 = -1) := by
        constructor
        · intro hb
          exact Classical.byContradiction fun hne => by
            have hz0 : z 0 ≠ 0 := fun h => hne (Or.inl h)
            have hzm1 : z 0 ≠ -1 := fun h => hne (Or.inr h)
            have := h0.2.1 hb hz0 hzm1; omega
        · intro hb
          exact Classical.byContradiction fun hne => by
            have hz0 : z 0 ≠ 0 := fun h => hne (Or.inl h)
            have hz1 : z 0 ≠ 1 := fun h => hne (Or.inr (Or.inl h))
            have hzm1 : z 0 ≠ -1 := fun h => hne (Or.inr (Or.inr h))
            have := h0.2.2.1 hb hz0 hz1 hzm1; omega
      have h0_eq : l5Coord false (b 0) (z 0) * l5Coord false (b 0) (z 0) =
          (if b 0 = true then (4 : Int) else if (z 0 == 0) = true then 0 else 16) := by
        rcases Bool.eq_false_or_eq_true (b 0) with hb | hb
        · have heq := h0.2.2.2.1 hb (h0_c.1 hb); rw [heq]; simp [hb]
        · exact h0.2.2.2.2 hb (h0_c.2 hb)
      refine ⟨fun i => ?_, by omega⟩
      match i with
      | ⟨0, _⟩ => exact h0_c
      | ⟨m + 1, hm⟩ => exact htail_c ⟨m, Nat.lt_of_succ_lt_succ hm⟩

private theorem normSqInt_l5_false_exact {n : Nat} (b : Fin n → Bool) (z : Fin n → Int)
    (hc : ∀ i : Fin n, (b i = true → z i = 0 ∨ z i = -1) ∧
                       (b i = false → z i = 0 ∨ z i = 1 ∨ z i = -1)) :
    normSqInt (fun i => l5Coord false (b i) (z i)) =
      4 * (boolWt b : Int) + 16 * (boolWt (fun i => !(b i) && !(z i == 0)) : Int) := by
  induction n with
  | zero => simp [normSqInt, boolWt]
  | succ m ih =>
      simp only [normSqInt, boolWt]
      rw [ih (fun i => b i.succ) (fun i => z i.succ) (fun i => hc i.succ)]
      have h0 := l5Coord_false_bounds (b 0) (z 0)
      rcases Bool.eq_false_or_eq_true (b 0) with hb | hb
      · have heq := h0.2.2.2.1 hb ((hc 0).1 hb)
        simp only [hb, ↓reduceIte, Bool.not_true, Bool.false_and, Bool.false_eq_true, Nat.zero_add] at heq ⊢
        omega
      · have heq := h0.2.2.2.2 hb ((hc 0).2 hb)
        rcases (hc 0).2 hb with hz | hz | hz <;> simp [hb, hz] at heq ⊢ <;> omega

private theorem boolWt_eq_one_iff : {n : Nat} → (p : Fin n → Bool) →
    (boolWt p = 1 ↔ ∃ i : Fin n, p i = true ∧ ∀ r : Fin n, r ≠ i → p r = false)
  | 0, _ => ⟨fun h => by simp [boolWt] at h, fun ⟨i, _⟩ => Fin.elim0 i⟩
  | _ + 1, p => by
      simp only [boolWt]
      constructor
      · intro h
        rcases Bool.eq_false_or_eq_true (p 0) with h0 | h0
        · simp only [h0, ↓reduceIte] at h
          have htail : boolWt (fun i => p i.succ) = 0 := by omega
          have hrest := (boolWt_eq_zero_iff (fun i => p i.succ)).mp htail
          refine ⟨0, h0, fun r hr => ?_⟩
          exact Fin.cases (fun hr0 => by exfalso; exact hr0 rfl) (fun m _ => hrest m) r hr
        · simp only [h0, Bool.false_eq_true, ↓reduceIte, Nat.zero_add] at h
          obtain ⟨j, hj, hrest⟩ := (boolWt_eq_one_iff (fun i => p i.succ)).mp h
          refine ⟨j.succ, hj, fun r hr => ?_⟩
          exact Fin.cases (fun _ => h0) (fun m hrm => hrest m (fun heq => hrm (congrArg Fin.succ heq))) r hr
      · rintro ⟨i, hi, hrest⟩
        refine Fin.cases ?_ ?_ i hi hrest
        · intro hi0 hrest0
          have htail : boolWt (fun j => p j.succ) = 0 :=
            (boolWt_eq_zero_iff _).mpr (fun j => hrest0 j.succ (Fin.succ_ne_zero j))
          simp [hi0, htail]
        · intro m him hrestm
          have h0 : p 0 = false := hrestm 0 (Fin.succ_ne_zero m).symm
          have htail : boolWt (fun j => p j.succ) = 1 :=
            (boolWt_eq_one_iff _).mpr ⟨m, him, fun r hr =>
              hrestm r.succ (fun h => hr (Fin.succ_inj.mp h))⟩
          simp [h0, htail]

private theorem boolWt_eq_two_iff : {n : Nat} → (p : Fin n → Bool) →
    (boolWt p = 2 ↔
      ∃ i j : Fin n, i.val < j.val ∧ p i = true ∧ p j = true ∧
        ∀ r : Fin n, r ≠ i → r ≠ j → p r = false)
  | 0, _ => ⟨fun h => by simp [boolWt] at h, fun ⟨i, _⟩ => Fin.elim0 i⟩
  | _ + 1, p => by
      simp only [boolWt]
      constructor
      · intro h
        rcases Bool.eq_false_or_eq_true (p 0) with h0 | h0
        · simp only [h0, ↓reduceIte] at h
          have htail : boolWt (fun k => p k.succ) = 1 := by omega
          obtain ⟨j, hj, hrest⟩ := (boolWt_eq_one_iff (fun k => p k.succ)).mp htail
          refine ⟨0, j.succ, Nat.zero_lt_succ j.val, h0, hj, fun r hr0 hrj => ?_⟩
          exact Fin.cases (fun hr0' _ => by exfalso; exact hr0' rfl)
            (fun m _ hrmj => hrest m (fun heq => hrmj (congrArg Fin.succ heq))) r hr0 hrj
        · simp only [h0, Bool.false_eq_true, ↓reduceIte, Nat.zero_add] at h
          obtain ⟨i, j, hij, hi, hj, hrest⟩ := (boolWt_eq_two_iff (fun k => p k.succ)).mp h
          refine ⟨i.succ, j.succ, Nat.succ_lt_succ hij, hi, hj, fun r hri hrj => ?_⟩
          exact Fin.cases (fun _ _ => h0)
            (fun m hrmi hrmj => hrest m (fun heq => hrmi (congrArg Fin.succ heq))
              (fun heq => hrmj (congrArg Fin.succ heq))) r hri hrj
      · rintro ⟨i, j, hij, hi, hj, hrest⟩
        refine Fin.cases ?_ ?_ i hij hi hrest
        · intro h0j hi0 hrest0
          refine Fin.cases (fun h _ _ => by simp at h) (fun m _ hjm hrestm => ?_) j h0j hj hrest0
          have htail : boolWt (fun k => p k.succ) = 1 :=
            (boolWt_eq_one_iff _).mpr ⟨m, hjm, fun r hr =>
              hrestm r.succ (Fin.succ_ne_zero r) (fun h => hr (Fin.succ_inj.mp h))⟩
          simp [hi0, htail]
        · intro m1 hm1j him1 hrest1
          refine Fin.cases (fun h _ _ => by simp at h) (fun m2 hm12 hjm2 hrest12 => ?_) j hm1j hj hrest1
          have h0 : p 0 = false := hrest12 0 (Fin.succ_ne_zero m1).symm (Fin.succ_ne_zero m2).symm
          have hlt : m1.val < m2.val := by simp [Fin.val_succ] at hm12; omega
          have htail : boolWt (fun k => p k.succ) = 2 :=
            (boolWt_eq_two_iff _).mpr ⟨m1, m2, hlt, him1, hjm2,
              fun r hr1 hr2 => hrest12 r.succ (fun h => hr1 (Fin.succ_inj.mp h))
                (fun h => hr2 (Fin.succ_inj.mp h))⟩
          simp [h0, htail]

private theorem sumInt_eq_zero_of_all : {n : Nat} → (z : Fin n → Int) →
    (∀ i, z i = 0) → sumInt z = 0
  | 0, _, _ => rfl
  | _ + 1, z, h => by
      simp only [sumInt, h 0, sumInt_eq_zero_of_all (fun i => z i.succ) (fun i => h i.succ)]
      rfl

private theorem sumInt_eq_one_coord : {n : Nat} → (z : Fin n → Int) → (i : Fin n) →
    (∀ r : Fin n, r ≠ i → z r = 0) → sumInt z = z i
  | 0, _, i, _ => Fin.elim0 i
  | _ + 1, z, i, h => by
      simp only [sumInt]
      refine Fin.cases ?_ ?_ i h
      · intro h0
        rw [sumInt_eq_zero_of_all (fun j => z j.succ) (fun j => h0 j.succ (Fin.succ_ne_zero j))]
        omega
      · intro m hm
        rw [hm 0 (Fin.succ_ne_zero m).symm,
            sumInt_eq_one_coord (fun j => z j.succ) m
              (fun r hr => hm r.succ (fun heq => hr (Fin.succ_inj.mp heq)))]
        omega

private theorem sumInt_eq_two_coords : {n : Nat} → (z : Fin n → Int) → (i j : Fin n) →
    i.val < j.val → (∀ r : Fin n, r ≠ i → r ≠ j → z r = 0) → sumInt z = z i + z j
  | 0, _, i, _, _, _ => Fin.elim0 i
  | _ + 1, z, i, j, hij, h => by
      simp only [sumInt]
      refine Fin.cases ?_ ?_ i hij h
      · intro h0j h0
        refine Fin.cases (fun h _ => by simp at h) (fun m _ hm => ?_) j h0j h0
        rw [sumInt_eq_one_coord (fun k => z k.succ) m
          (fun r hr => hm r.succ (Fin.succ_ne_zero r) (fun heq => hr (Fin.succ_inj.mp heq)))]
      · intro m1 hm1j hm1
        refine Fin.cases (fun h _ => by simp at h) (fun m2 hm12 hm12_zero => ?_) j hm1j hm1
        have hlt : m1.val < m2.val := by simp [Fin.val_succ] at hm12; omega
        rw [hm12_zero 0 (Fin.succ_ne_zero m1).symm (Fin.succ_ne_zero m2).symm,
            sumInt_eq_two_coords (fun k => z k.succ) m1 m2 hlt
              (fun r hr1 hr2 => hm12_zero r.succ (fun heq => hr1 (Fin.succ_inj.mp heq))
                (fun heq => hr2 (Fin.succ_inj.mp heq)))]
        omega

/-! #### Inclusions, Syndrome Lift, & Additive Homomorphism Index Towers (`B2(d)`) -/

private theorem zero_inEBCH : inEBCH (fun _ => false) := by
  intro β γ c
  have h : (fun x : Fin 32 => false && dualEBCHCodeword β γ c x) = fun _ => false := rfl
  rw [h]; decide

private theorem one_inEBCH : inEBCH (fun _ => true) := by
  intro β γ c
  have h : boolWt (fun x : Fin 32 => true && dualEBCHCodeword β γ c x) = dualEBCHWt β γ c := rfl
  rw [h]
  have hm4 : dualEBCHWt β γ c % 4 = 0 := by
    by_cases hβ : β.val = 0
    · have : β = ⟨0, by decide⟩ := Fin.ext hβ
      subst this; exact dualEBCHWt_zero_mod4 γ c
    · rw [dualEBCHWt_scale β γ c hβ]; exact dualEBCHWt_one_mod4 _ c
  omega

private theorem ebchSyndrome_zero (r : Fin 11) : ebchSyndrome (fun _ => false) r = false := by
  dsimp only [ebchSyndrome]
  have h : boolWt (fun x : Fin 32 => false && dualEBCHCodeword (ebchDualBasisGen r).1
      (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x) = 0 :=
    (boolWt_eq_zero_iff _).mpr (fun _ => rfl)
  rw [h]; rfl

private theorem ebchSyndrome_xor (b1 b2 : Fin 32 → Bool) (r : Fin 11) :
    ebchSyndrome (fun x => xor (b1 x) (b2 x)) r =
      xor (ebchSyndrome b1 r) (ebchSyndrome b2 r) := by
  dsimp only [ebchSyndrome]
  have hfun : (fun x : Fin 32 => xor (b1 x) (b2 x) &&
        dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x) =
      (fun x : Fin 32 =>
        xor (b1 x && dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x)
            (b2 x && dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x)) := by
    funext x
    cases b1 x <;> cases b2 x <;>
      cases dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x <;> rfl
  rw [hfun, boolWt_xor_mod2]
  have h1 : boolWt (fun x => b1 x && dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x) % 2 = 0 ∨
      boolWt (fun x => b1 x && dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x) % 2 = 1 := by omega
  have h2 : boolWt (fun x => b2 x && dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x) % 2 = 0 ∨
      boolWt (fun x => b2 x && dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x) % 2 = 1 := by omega
  rcases h1 with h1 | h1 <;> rcases h2 with h2 | h2
  · have h : (boolWt (fun x => b1 x && dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x) +
        boolWt (fun x => b2 x && dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x)) % 2 = 0 := by omega
    rw [h, h1, h2]; rfl
  · have h : (boolWt (fun x => b1 x && dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x) +
        boolWt (fun x => b2 x && dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x)) % 2 = 1 := by omega
    rw [h, h1, h2]; rfl
  · have h : (boolWt (fun x => b1 x && dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x) +
        boolWt (fun x => b2 x && dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x)) % 2 = 1 := by omega
    rw [h, h1, h2]; rfl
  · have h : (boolWt (fun x => b1 x && dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x) +
        boolWt (fun x => b2 x && dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x)) % 2 = 0 := by omega
    rw [h, h1, h2]; rfl

private theorem ebchSyndrome_basis (k r : Fin 11) :
    ebchSyndrome (ebchSyndromeBasis k) r = (k == r) := by
  dsimp only [ebchSyndrome]
  have hfun : (fun x : Fin 32 => ebchSyndromeBasis k x &&
        dualEBCHCodeword (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x) =
      (fun x : Fin 32 => ebchSyndromeBasis k x &&
        xor (xor (gf32TraceFast (gf32MulFast (ebchDualBasisGen r).1 (gf32CubeFast x)))
                 (gf32TraceFast (gf32MulFast (ebchDualBasisGen r).2.1 x)))
            (ebchDualBasisGen r).2.2) := by
    funext x
    rw [dualEBCHCodeword_eq_fast, gf32Mul_eq_fast, gf32Mul_eq_fast, gf32Pow_three_eq_fast]
  rw [hfun]
  clear hfun
  revert k r; decide

private theorem ebchSyndrome_lift (s : Fin 11 → Bool) :
    ebchSyndrome (ebchSyndromeLift s) = s := by
  have hgo : ∀ (m : Nat), m ≤ 11 → ∀ (r : Fin 11),
      ebchSyndrome (fun x => ebchSyndromeLift.go s x m) r = if r.val < m then s r else false := by
    intro m
    induction m with
    | zero =>
        intro _ r
        have h0 : (fun x : Fin 32 => ebchSyndromeLift.go s x 0) = fun _ => false := rfl
        rw [h0]; simp only [Nat.not_lt_zero, ↓reduceIte]; exact ebchSyndrome_zero r
    | succ m' ih =>
        intro hm r
        have hm' : m' < 11 := hm
        have hstep : (fun x : Fin 32 => ebchSyndromeLift.go s x (m' + 1)) =
            (fun x : Fin 32 =>
              xor (s ⟨m', hm'⟩ && ebchSyndromeBasis ⟨m', hm'⟩ x)
                  (ebchSyndromeLift.go s x m')) := by
          funext x
          change (if h : m' < 11 then xor (s ⟨m', h⟩ && ebchSyndromeBasis ⟨m', h⟩ x)
            (ebchSyndromeLift.go s x m') else ebchSyndromeLift.go s x m') = _
          simp only [hm', ↓reduceDIte]
        rw [hstep, ebchSyndrome_xor, ih (Nat.le_of_succ_le hm) r]
        have hterm : ebchSyndrome (fun x => s ⟨m', hm'⟩ && ebchSyndromeBasis ⟨m', hm'⟩ x) r =
            (s ⟨m', hm'⟩ && (⟨m', hm'⟩ == r)) := by
          rcases Bool.eq_false_or_eq_true (s ⟨m', hm'⟩) with hs | hs
          · simp only [hs, Bool.true_and]
            exact ebchSyndrome_basis ⟨m', hm'⟩ r
          · simp only [hs, Bool.false_and]
            exact ebchSyndrome_zero r
        rw [hterm]
        by_cases hlt : r.val < m'
        · have hne : (⟨m', hm'⟩ : Fin 11) ≠ r := fun h => by
            have hv : m' = r.val := congrArg Fin.val h
            omega
          have hlt2 : r.val < m' + 1 := Nat.lt_succ_of_lt hlt
          simp only [beq_false_of_ne hne, hlt, hlt2, ↓reduceIte, Bool.and_false, Bool.false_xor]
        · by_cases heq : r.val = m'
          · have hreq : r = ⟨m', hm'⟩ := Fin.ext heq
            subst hreq
            have hlt1 : ¬ ((⟨m', hm'⟩ : Fin 11).val < m') := Nat.lt_irrefl m'
            have hlt2 : (⟨m', hm'⟩ : Fin 11).val < m' + 1 := Nat.lt_succ_self m'
            simp only [beq_self_eq_true, hlt1, hlt2, ↓reduceIte, Bool.and_true, Bool.xor_false]
          · have hne : (⟨m', hm'⟩ : Fin 11) ≠ r := fun h => heq (congrArg Fin.val h).symm
            have hlt2 : ¬ (r.val < m' + 1) := by omega
            simp only [beq_false_of_ne hne, hlt, hlt2, ↓reduceIte, Bool.and_false, Bool.false_xor]
  funext r
  have h11 := hgo 11 (Nat.le_refl 11) r
  have hlt : r.val < 11 := r.isLt
  simp only [hlt, ↓reduceIte] at h11
  exact h11

private theorem inEBCH_iff_syndrome_zero (b : Fin 32 → Bool) :
    inEBCH b ↔ ebchSyndrome b = fun _ => false := by
  constructor
  · intro hb
    funext r
    dsimp only [ebchSyndrome]
    rw [hb (ebchDualBasisGen r).1 (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2]; rfl
  · intro hsyn β γ c
    have hbasis : ∀ r : Fin 11,
        boolWt (fun x => b x && dualEBCHCodeword (ebchDualBasisGen r).1
          (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x) % 2 = 0 := by
      intro r
      have hr := congrFun hsyn r
      dsimp only [ebchSyndrome] at hr
      have hne : boolWt (fun x => b x && dualEBCHCodeword (ebchDualBasisGen r).1
          (ebchDualBasisGen r).2.1 (ebchDualBasisGen r).2.2 x) % 2 ≠ 1 := by
        simpa using hr
      omega
    have hxor : ∀ u v : Fin 32 → Bool,
        boolWt (fun x => b x && u x) % 2 = 0 →
        boolWt (fun x => b x && v x) % 2 = 0 →
        boolWt (fun x => b x && xor (u x) (v x)) % 2 = 0 := by
      intro u v hu hv
      have hfun : (fun x => b x && xor (u x) (v x)) = (fun x => xor (b x && u x) (b x && v x)) := by
        funext x; cases b x <;> cases u x <;> cases v x <;> rfl
      rw [hfun, boolWt_xor_mod2]; omega
    have h0 : boolWt (fun x => b x && dualEBCHCodeword 0 0 false x) % 2 = 0 := by
      have hfalse : ∀ x : Fin 32, dualEBCHCodeword 0 0 false x = false := fun x => by
        rw [dualEBCHCodeword_eq_fast, gf32Mul_eq_fast, gf32Mul_eq_fast]
        have hm0 : ∀ y : Fin 32, gf32MulFast 0 y = 0 := fun _ => rfl
        rw [hm0, hm0]; rfl
      have hfun : (fun x => b x && dualEBCHCodeword 0 0 false x) = fun _ => false := by
        funext x; rw [hfalse x]; simp
      rw [hfun]; decide
    have hcomb : ∀ β1 β2 γ1 γ2 : Fin 32, ∀ c1 c2 : Bool,
        boolWt (fun x => b x && dualEBCHCodeword β1 γ1 c1 x) % 2 = 0 →
        boolWt (fun x => b x && dualEBCHCodeword β2 γ2 c2 x) % 2 = 0 →
        boolWt (fun x => b x && dualEBCHCodeword (gf32Xor β1 β2) (gf32Xor γ1 γ2) (xor c1 c2) x) % 2 = 0 := by
      intro β1 β2 γ1 γ2 c1 c2 h1 h2
      have hfun : (fun x => b x && dualEBCHCodeword (gf32Xor β1 β2) (gf32Xor γ1 γ2) (xor c1 c2) x) =
          (fun x => b x && xor (dualEBCHCodeword β1 γ1 c1 x) (dualEBCHCodeword β2 γ2 c2 x)) := by
        funext x; rw [dualEBCHCodeword_linear]
      rw [hfun]; exact hxor _ _ h1 h2
    have hβ_bit : ∀ (flag : Bool) (u : Fin 32),
        boolWt (fun x => b x && dualEBCHCodeword u 0 false x) % 2 = 0 →
        boolWt (fun x => b x && dualEBCHCodeword (if flag then u else 0) 0 false x) % 2 = 0 := by
      intro flag u hu; cases flag; exact h0; exact hu
    have hγ_bit : ∀ (flag : Bool) (u : Fin 32),
        boolWt (fun x => b x && dualEBCHCodeword 0 u false x) % 2 = 0 →
        boolWt (fun x => b x && dualEBCHCodeword 0 (if flag then u else 0) false x) % 2 = 0 := by
      intro flag u hu; cases flag; exact h0; exact hu
    have hβ : boolWt (fun x => b x && dualEBCHCodeword β 0 false x) % 2 = 0 := by
      have hb0 := hβ_bit (bit5 β 0) 1 (hbasis ⟨0, by decide⟩)
      have hb1 := hβ_bit (bit5 β 1) 2 (hbasis ⟨1, by decide⟩)
      have hb2 := hβ_bit (bit5 β 2) 4 (hbasis ⟨2, by decide⟩)
      have hb3 := hβ_bit (bit5 β 3) 8 (hbasis ⟨3, by decide⟩)
      have hb4 := hβ_bit (bit5 β 4) 16 (hbasis ⟨4, by decide⟩)
      have h34 := hcomb _ _ 0 0 false false hb3 hb4
      have h234 := hcomb _ _ 0 0 false false hb2 (by simpa only [gf32Xor_self, Bool.xor_false] using h34)
      have h1234 := hcomb _ _ 0 0 false false hb1 (by simpa only [gf32Xor_self, Bool.xor_false] using h234)
      have hall := hcomb _ _ 0 0 false false hb0 (by simpa only [gf32Xor_self, Bool.xor_false] using h1234)
      simp only [gf32Xor_self, Bool.xor_false] at hall
      rw [← gf32_basis_expand β] at hall
      exact hall
    have hγ : boolWt (fun x => b x && dualEBCHCodeword 0 γ false x) % 2 = 0 := by
      have hg0 := hγ_bit (bit5 γ 0) 1 (hbasis ⟨5, by decide⟩)
      have hg1 := hγ_bit (bit5 γ 1) 2 (hbasis ⟨6, by decide⟩)
      have hg2 := hγ_bit (bit5 γ 2) 4 (hbasis ⟨7, by decide⟩)
      have hg3 := hγ_bit (bit5 γ 3) 8 (hbasis ⟨8, by decide⟩)
      have hg4 := hγ_bit (bit5 γ 4) 16 (hbasis ⟨9, by decide⟩)
      have h34 := hcomb 0 0 _ _ false false hg3 hg4
      have h234 := hcomb 0 0 _ _ false false hg2 (by simpa only [gf32Xor_self, Bool.xor_false] using h34)
      have h1234 := hcomb 0 0 _ _ false false hg1 (by simpa only [gf32Xor_self, Bool.xor_false] using h234)
      have hall := hcomb 0 0 _ _ false false hg0 (by simpa only [gf32Xor_self, Bool.xor_false] using h1234)
      simp only [gf32Xor_self, Bool.xor_false] at hall
      rw [← gf32_basis_expand γ] at hall
      exact hall
    have hc : boolWt (fun x => b x && dualEBCHCodeword 0 0 c x) % 2 = 0 := by
      cases c
      · exact h0
      · exact hbasis ⟨10, by decide⟩
    have hβγ := hcomb β 0 0 γ false false hβ hγ
    have hall := hcomb (gf32Xor β 0) 0 (gf32Xor 0 γ) 0 (xor false false) c hβγ hc
    simpa only [gf32Xor_zero_right, gf32Xor_zero_left, Bool.false_xor] using hall

private theorem l5Stage1_decomp (x : Fin 32 → Int) (hx : inL5Stage1 x) :
    ∀ i : Fin 32, x i = l5Vec (x 0 % 2 != 0) (l5ExtractB x) (l5ExtractZ x) i := by
  intro i
  have hev : (x i - x 0) % 2 = 0 :=
    Fin.cases (by omega) (fun m => hx m) i
  unfold l5Vec l5ExtractZ l5ExtractB
  have hx0 : x 0 % 2 = 0 ∨ x 0 % 2 = 1 := by omega
  rcases hx0 with hx0 | hx0
  · rw [hx0]
    have hb : ((x i - 0) / 2) % 2 = 0 ∨ ((x i - 0) / 2) % 2 = 1 := by omega
    rcases hb with hb | hb
    · have hne : (((x i - 0) / 2) % 2 != 0) = false := by rw [hb]; rfl
      rw [hne]; simp only [Bool.false_eq_true, ↓reduceIte, bne_self_eq_false]; omega
    · have hne : (((x i - 0) / 2) % 2 != 0) = true := by rw [hb]; rfl
      rw [hne]; simp only [↓reduceIte, bne_self_eq_false, Bool.false_eq_true]; omega
  · rw [hx0]
    have hb : ((x i - 1) / 2) % 2 = 0 ∨ ((x i - 1) / 2) % 2 = 1 := by omega
    rcases hb with hb | hb
    · have hne : (((x i - 1) / 2) % 2 != 0) = false := by rw [hb]; rfl
      have h10 : ((1 : Int) != 0) = true := rfl
      rw [hne, h10]; simp only [Bool.false_eq_true, ↓reduceIte]; omega
    · have hne : (((x i - 1) / 2) % 2 != 0) = true := by rw [hb]; rfl
      have h10 : ((1 : Int) != 0) = true := rfl
      rw [hne, h10]; simp only [↓reduceIte]; omega

private theorem l5Extract_l5Vec (h : Bool) (b : Fin 32 → Bool) (z : Fin 32 → Int) :
    inL5Stage1 (l5Vec h b z) ∧
    l5ExtractB (l5Vec h b z) = b ∧
    l5ExtractZ (l5Vec h b z) = z := by
  have h0mod : l5Vec h b z 0 % 2 = if h then 1 else 0 := by
    unfold l5Vec; cases h <;> cases b 0 <;> simp <;> omega
  refine ⟨fun i => by unfold l5Vec; omega, ?_, ?_⟩
  · funext i
    unfold l5ExtractB; rw [h0mod]
    unfold l5Vec
    cases h <;> rcases Bool.eq_false_or_eq_true (b i) with hbi | hbi <;> simp [hbi] <;> omega
  · funext i
    have hbi_eq : l5ExtractB (l5Vec h b z) i = b i := by
      unfold l5ExtractB; rw [h0mod]
      unfold l5Vec
      cases h <;> rcases Bool.eq_false_or_eq_true (b i) with hbi | hbi <;> simp [hbi] <;> omega
    unfold l5ExtractZ; rw [h0mod, hbi_eq]
    unfold l5Vec
    cases h <;> rcases Bool.eq_false_or_eq_true (b i) with hbi | hbi <;> simp [hbi] <;> omega

private def l5AddCarry (hu hv a b : Bool) : Bool :=
  if hu && hv then (a || b) else (a && b)

private theorem l5Vec_add_coord (hu hv a b : Bool) (zu zv : Int) :
    l5Coord hu a zu + l5Coord hv b zv =
      l5Coord (xor hu hv) (xor (xor a b) (hu && hv))
        (zu + zv + if l5AddCarry hu hv a b then 1 else 0) := by
  unfold l5Coord l5AddCarry
  cases hu <;> cases hv <;> cases a <;> cases b <;> simp <;> omega

private theorem boolWt_l5AddCarry : {n : Nat} → (hu hv : Bool) → (bu bv : Fin n → Bool) →
    boolWt (fun i => xor (xor (bu i) (bv i)) (hu && hv)) +
      2 * boolWt (fun i => l5AddCarry hu hv (bu i) (bv i)) =
    (if hu && hv then n else 0) + boolWt bu + boolWt bv
  | 0, hu, hv, _, _ => by cases hu <;> cases hv <;> rfl
  | n + 1, hu, hv, bu, bv => by
      simp only [boolWt]
      have ih := boolWt_l5AddCarry hu hv (fun i => bu i.succ) (fun i => bv i.succ)
      unfold l5AddCarry at ih ⊢
      cases hu <;> cases hv <;>
        rcases Bool.eq_false_or_eq_true (bu 0) with ha | ha <;>
        rcases Bool.eq_false_or_eq_true (bv 0) with hb | hb <;>
        simp [ha, hb] at ih ⊢ <;> omega

private theorem sumInt_bool_eq_boolWt : {n : Nat} → (p : Fin n → Bool) →
    sumInt (fun i => if p i then (1 : Int) else 0) = (boolWt p : Int)
  | 0, _ => rfl
  | _ + 1, p => by
      simp only [sumInt, boolWt, sumInt_bool_eq_boolWt (fun i => p i.succ)]
      rcases Bool.eq_false_or_eq_true (p 0) with h0 | h0 <;> simp [h0] <;> omega

theorem thm_u1_2_l5_mod8_and_shell_count :
    (∀ β1 β2 γ1 γ2 x : Fin 32, ∀ c1 c2 : Bool,
      dualEBCHCodeword (gf32Xor β1 β2) (gf32Xor γ1 γ2) (xor c1 c2) x =
        xor (dualEBCHCodeword β1 γ1 c1 x) (dualEBCHCodeword β2 γ2 c2 x)) ∧
    (∀ β1 β2 γ1 γ2 : Fin 32, ∀ c1 c2 : Bool,
      (∀ x : Fin 32, dualEBCHCodeword β1 γ1 c1 x = dualEBCHCodeword β2 γ2 c2 x) →
        β1 = β2 ∧ γ1 = γ2 ∧ c1 = c2) ∧
    (∀ β γ : Fin 32, ∀ c : Bool, dualEBCHWt β γ c % 4 = 0) ∧
    (∀ β : Fin 32, β.val ≠ 0 →
      countDualWtForBetaC β false 12 + countDualWtForBetaC β true 12 = 16 ∧
      countDualWtForBetaC β false 16 + countDualWtForBetaC β true 16 = 32 ∧
      countDualWtForBetaC β false 20 + countDualWtForBetaC β true 20 = 16) ∧
    (countDualWtForBetaC ⟨0, by decide⟩ false 0 + countDualWtForBetaC ⟨0, by decide⟩ true 0 = 1 ∧
      countDualWtForBetaC ⟨0, by decide⟩ false 16 + countDualWtForBetaC ⟨0, by decide⟩ true 16 = 62 ∧
      countDualWtForBetaC ⟨0, by decide⟩ false 32 + countDualWtForBetaC ⟨0, by decide⟩ true 32 = 1) ∧
    (∀ (n k : Nat) (v : Fin n → Bool),
      sumOverWeight n k (fun b => boolChar b v) = krawtchouk k (boolWt v) n) ∧
    (∀ k : Nat, 2048 * ebchWeightCount k = macWilliamsEBCHNum k) ∧
    (ebchWeightCount 0 = 1 ∧ ebchWeightCount 2 = 0 ∧ ebchWeightCount 4 = 0 ∧
      ebchWeightCount 6 = 992 ∧ ebchWeightCount 8 = 10540) ∧
    (∀ b : Fin 32 → Bool, inEBCH b → boolWt b % 2 = 0 ∧ boolWt b ≠ 2 ∧ boolWt b ≠ 4) ∧
    (ebchTotalCount = (2 ^ 21 : Int) ∧ ebchMod4Count = ((2 ^ 21 + 2 ^ 16) / 2 : Int) ∧
      ebchMod4Count = 1081344) ∧
    (∀ (h : Bool) (b : Fin 32 → Bool) (z : Fin 32 → Int),
      inL5 (l5Vec h b z) ↔ (inEBCH b ∧ sumInt z % 2 = ((boolWt b / 2 : Nat) : Int) % 2)) ∧
    (∀ k : Nat, 1 ≤ k → ∀ target : Bool, paritySignCount k target = 2 ^ (k - 1)) ∧
    (∀ (h : Bool) (b : Fin 32 → Bool) (z : Fin 32 → Int),
      (inL5 (l5Vec h b z) ∧ normSqInt (l5Vec h b z) = 24) ↔
        (h = false ∧ inEBCH b ∧ boolWt b = 6 ∧
          (∀ i : Fin 32, (b i = true → (z i = 0 ∨ z i = -1)) ∧ (b i = false → z i = 0)) ∧
          sumInt z % 2 = 1)) ∧
    (∀ (h : Bool) (b : Fin 32 → Bool) (z : Fin 32 → Int),
      (inL5 (l5Vec h b z) ∧ normSqInt (l5Vec h b z) = 32) ↔
        ((h = true ∧ inEBCH b ∧ boolWt b % 4 = 0 ∧ ∀ i : Fin 32, z i = if b i then -1 else 0) ∨
         (h = false ∧ (∀ i : Fin 32, b i = false) ∧
           ∃ i j : Fin 32, i.val < j.val ∧ (z i = 1 ∨ z i = -1) ∧ (z j = 1 ∨ z j = -1) ∧
             ∀ r : Fin 32, r ≠ i → r ≠ j → z r = 0) ∨
         (h = false ∧ inEBCH b ∧ boolWt b = 8 ∧
           (∀ i : Fin 32, (b i = true → (z i = 0 ∨ z i = -1)) ∧ (b i = false → z i = 0)) ∧
           sumInt z % 2 = 0))) ∧
    (∀ x : Fin 32 → Int, inL5 x → normSqInt x < 32 → normSqInt x = 0 ∨ normSqInt x = 24) ∧
    (ebchWeightCount 6 * (paritySignCount 6 true : Int) = 31744 ∧
      (binom 32 2 * 4 : Int) = 1984 ∧
      ebchWeightCount 8 * (paritySignCount 8 false : Int) = 1349120 ∧
      ebchMod4Count + (binom 32 2 * 4 : Int) + ebchWeightCount 8 * (paritySignCount 8 false : Int) = 2432448 ∧
      2432448 + ebchWeightCount 6 * (paritySignCount 6 true : Int) = 2464192 ∧
      (1984 : Rat) / (2432448 : Rat) = (31 : Rat) / (38007 : Rat) ∧
      (31 : Rat) / (38007 : Rat) < (1 : Rat) / (1000 : Rat)) ∧
    ((∀ x : Fin 32 → Int, in16D8_4 x → inL5 x) ∧
      (∀ x : Fin 32 → Int, in16Phi32D8_4 x → inL5 x) ∧
      (∀ x : Fin 32 → Int, inL5Stage1 x ↔ l5Stage1Bits x = fun _ => false) ∧
      (∀ u v : Fin 32 → Int, ∀ i : Fin 31,
        l5Stage1Bits (fun k => u k - v k) i = xor (l5Stage1Bits u i) (l5Stage1Bits v i)) ∧
      (∀ s : Fin 31 → Bool, ∃ x : Fin 32 → Int, l5Stage1Bits x = s) ∧
      (∀ b : Fin 32 → Bool, inEBCH b ↔ ebchSyndrome b = fun _ => false) ∧
      (∀ s : Fin 11 → Bool, ebchSyndrome (ebchSyndromeLift s) = s) ∧
      (∀ x : Fin 32 → Int, inL5Stage1 x →
        (inL5Stage2 x ↔ ebchSyndrome (l5ExtractB x) = fun _ => false)) ∧
      (∀ u v : Fin 32 → Int, inL5Stage1 u → inL5Stage1 v → ∀ r : Fin 11,
        ebchSyndrome (l5ExtractB (fun k => u k + v k)) r =
          xor (ebchSyndrome (l5ExtractB u) r) (ebchSyndrome (l5ExtractB v) r)) ∧
      (∀ s : Fin 11 → Bool, ∃ x : Fin 32 → Int, inL5Stage1 x ∧ ebchSyndrome (l5ExtractB x) = s) ∧
      (∀ x : Fin 32 → Int, inL5Stage2 x → (inL5 x ↔ l5Stage3Bit x = false)) ∧
      (∀ u v : Fin 32 → Int, inL5Stage2 u → inL5Stage2 v →
        l5Stage3Bit (fun k => u k + v k) = xor (l5Stage3Bit u) (l5Stage3Bit v)) ∧
      (∀ p : Bool, ∃ x : Fin 32 → Int, inL5Stage2 x ∧ l5Stage3Bit x = p) ∧
      (∀ r : Fin 32 → Fin 16, ∃ x : Fin 32 → Int, ∀ i : Fin 32, x i % 16 = (r i).val) ∧
      (∀ x : Fin 32 → Int, in16Z32 x →
        (in16D8_4 x ↔ ∀ blk : Fin 4, sumInt (block8Of32 (fun i => x i / 16) blk) % 2 = 0)) ∧
      (∀ s : Fin 4 → Bool, ∃ x : Fin 32 → Int, in16Z32 x ∧
        ∀ blk : Fin 4, (sumInt (block8Of32 (fun i => x i / 16) blk) % 2 != 0) = s blk) ∧
      (∀ x : Fin 32 → Int, in16Z32 x →
        (in16Phi32D8_4 x ↔
          ∀ blk : Fin 4, phi8D8CosetBits (block8Of32 (fun i => x i / 16) blk) = (fun _ => false, false))) ∧
      (∀ s : Fin 4 → (Fin 4 → Bool) × Bool, ∃ x : Fin 32 → Int, in16Z32 x ∧
        ∀ blk : Fin 4, phi8D8CosetBits (block8Of32 (fun i => x i / 16) blk) = s blk) ∧
      (2 ^ 31 * 2 ^ 11 * 2 ^ 1 = 2 ^ 43 ∧
        16 ^ 32 * 2 ^ 4 = 2 ^ 132 ∧
        16 ^ 32 * 32 ^ 4 = 2 ^ 148 ∧
        2 ^ 132 = 2 ^ 43 * 2 ^ 89 ∧
        2 ^ 148 = 2 ^ 43 * 2 ^ 105)) := by
  have hwt0 : ebchWeightCount 0 = 1 := by
    have h := macWilliams_ebch 0; rw [macWilliamsEBCHNum_eq_fast] at h
    have hv : macWilliamsEBCHNumFast 0 = 2048 * 1 := by decide
    omega
  have hwt2 : ebchWeightCount 2 = 0 := by
    have h := macWilliams_ebch 2; rw [macWilliamsEBCHNum_eq_fast] at h
    have hv : macWilliamsEBCHNumFast 2 = 0 := by decide
    omega
  have hwt4 : ebchWeightCount 4 = 0 := by
    have h := macWilliams_ebch 4; rw [macWilliamsEBCHNum_eq_fast] at h
    have hv : macWilliamsEBCHNumFast 4 = 0 := by decide
    omega
  have hwt6 : ebchWeightCount 6 = 992 := by
    have h := macWilliams_ebch 6; rw [macWilliamsEBCHNum_eq_fast] at h
    have hv : macWilliamsEBCHNumFast 6 = 2048 * 992 := by decide
    omega
  have hwt8 : ebchWeightCount 8 = 10540 := by
    have h := macWilliams_ebch 8; rw [macWilliamsEBCHNum_eq_fast] at h
    have hv : macWilliamsEBCHNumFast 8 = 2048 * 10540 := by decide
    omega
  have hebch_dist : ∀ b : Fin 32 → Bool, inEBCH b →
      boolWt b % 2 = 0 ∧ boolWt b ≠ 2 ∧ boolWt b ≠ 4 := by
    intro b hb
    refine ⟨inEBCH_even b hb, ?_, ?_⟩
    · intro hw2
      have hge := sumOverWeight_ge_point 32 2
        (fun u => @ite Int (inEBCH u) (Classical.propDecidable _) 1 0)
        (fun u => by by_cases h : inEBCH u <;> simp [h]) b hw2
      simp only [hb, ↓reduceIte] at hge
      change 1 ≤ ebchWeightCount 2 at hge; omega
    · intro hw4
      have hge := sumOverWeight_ge_point 32 4
        (fun u => @ite Int (inEBCH u) (Classical.propDecidable _) 1 0)
        (fun u => by by_cases h : inEBCH u <;> simp [h]) b hw4
      simp only [hb, ↓reduceIte] at hge
      change 1 ≤ ebchWeightCount 4 at hge; omega
  have hl5_iff : ∀ (h : Bool) (b : Fin 32 → Bool) (z : Fin 32 → Int),
      inL5 (l5Vec h b z) ↔ (inEBCH b ∧ sumInt z % 2 = ((boolWt b / 2 : Nat) : Int) % 2) := by
    intro h b z
    constructor
    · rintro ⟨h', b', z', heq, hebch, hpar⟩
      obtain ⟨rfl, rfl, rfl⟩ := l5Vec_unique h h' b b' z z' heq
      exact ⟨hebch, hpar⟩
    · rintro ⟨hebch, hpar⟩
      exact ⟨h, b, z, fun _ => rfl, hebch, hpar⟩
  have hmod4_val : ebchMod4Count = 1081344 := by rw [ebchMod4Count_eq]; decide
  refine ⟨dualEBCHCodeword_linear, dualEBCHCodeword_inj, ?_, ?_, dualEBCH_counts_zero,
    sumOverWeight_boolChar, macWilliams_ebch, ⟨hwt0, hwt2, hwt4, hwt6, hwt8⟩, hebch_dist,
    ⟨ebchTotalCount_eq, ebchMod4Count_eq, hmod4_val⟩, hl5_iff, paritySignCount_eq,
    ?_, ?_, ?_, ?_, ?_⟩
  · -- (3) dualEBCHWt % 4 = 0
    intro β γ c
    by_cases hβ : β.val = 0
    · have : β = ⟨0, by decide⟩ := Fin.ext hβ
      subst this; exact dualEBCHWt_zero_mod4 γ c
    · rw [dualEBCHWt_scale β γ c hβ]
      exact dualEBCHWt_one_mod4 _ c
  · -- (4) nonzero β counts
    intro β hβ
    rw [countDualWtForBetaC_scale β false 12 hβ, countDualWtForBetaC_scale β true 12 hβ,
        countDualWtForBetaC_scale β false 16 hβ, countDualWtForBetaC_scale β true 16 hβ,
        countDualWtForBetaC_scale β false 20 hβ, countDualWtForBetaC_scale β true 20 hβ]
    exact dualEBCH_counts_one
  · -- (13) Exact classification of norm^2 = 24 shell
    intro h b z
    constructor
    · rintro ⟨hl5, hnorm⟩
      obtain ⟨hebch, hpar⟩ := (hl5_iff h b z).mp hl5
      cases h
      · obtain ⟨hc, heq⟩ := (normSqInt_l5_false b z).2 (by change normSqInt (l5Vec false b z) ≤ 32; omega)
        change normSqInt (l5Vec false b z) = _ at heq
        obtain ⟨hev, hne2, hne4⟩ := hebch_dist b hebch
        have hbw6 : boolWt b = 6 := by omega
        have hnz0 : boolWt (fun i => !(b i) && !(z i == 0)) = 0 := by omega
        have hnz_all := (boolWt_eq_zero_iff _).mp hnz0
        refine ⟨rfl, hebch, hbw6, fun i => ⟨(hc i).1, fun hbf => ?_⟩, ?_⟩
        · have hi := hnz_all i
          simp only [hbf, Bool.not_false, Bool.true_and, Bool.not_eq_false', beq_iff_eq] at hi
          exact hi
        · rw [hpar, hbw6]; decide
      · exfalso
        have h32 := (normSqInt_l5_true b z).1
        change (32 : Int) ≤ normSqInt (l5Vec true b z) at h32; omega
    · rintro ⟨rfl, hebch, hbw6, hc, hsum1⟩
      refine ⟨(hl5_iff false b z).mpr ⟨hebch, by rw [hsum1, hbw6]; decide⟩, ?_⟩
      have hc' : ∀ i : Fin 32, (b i = true → z i = 0 ∨ z i = -1) ∧
          (b i = false → z i = 0 ∨ z i = 1 ∨ z i = -1) :=
        fun i => ⟨(hc i).1, fun hbf => Or.inl ((hc i).2 hbf)⟩
      have heq := normSqInt_l5_false_exact b z hc'
      have hnz0 : boolWt (fun i => !(b i) && !(z i == 0)) = 0 :=
        (boolWt_eq_zero_iff _).mpr fun i => by
          rcases Bool.eq_false_or_eq_true (b i) with hbi | hbi
          · simp [hbi]
          · simp [hbi, (hc i).2 hbi]
      change normSqInt (l5Vec false b z) = _ at heq
      rw [hbw6, hnz0] at heq; omega
  · -- (14) Exact classification of norm^2 = 32 shell (3 disjoint classes)
    intro h b z
    constructor
    · rintro ⟨hl5, hnorm⟩
      obtain ⟨hebch, hpar⟩ := (hl5_iff h b z).mp hl5
      cases h
      · obtain ⟨hc, heq⟩ := (normSqInt_l5_false b z).2 (by change normSqInt (l5Vec false b z) ≤ 32; omega)
        change normSqInt (l5Vec false b z) = _ at heq
        obtain ⟨hev, hne2, hne4⟩ := hebch_dist b hebch
        have hcases : (boolWt b = 0 ∧ boolWt (fun i => !(b i) && !(z i == 0)) = 2) ∨
            (boolWt b = 8 ∧ boolWt (fun i => !(b i) && !(z i == 0)) = 0) := by omega
        rcases hcases with ⟨hbw0, hnz2⟩ | ⟨hbw8, hnz0⟩
        · right; left
          have hball := (boolWt_eq_zero_iff b).mp hbw0
          have hnz_eq : (fun i : Fin 32 => !(b i) && !(z i == 0)) = (fun i => !(z i == 0)) := by
            funext i; simp [hball i]
          rw [hnz_eq] at hnz2
          obtain ⟨i, j, hij, hi, hj, hrest⟩ := (boolWt_eq_two_iff _).mp hnz2
          have hzi : z i = 1 ∨ z i = -1 := by
            simp only [Bool.not_eq_true', beq_eq_false_iff_ne] at hi
            rcases (hc i).2 (hball i) with h0 | h1 | hm1
            · exfalso; exact hi h0
            · exact Or.inl h1
            · exact Or.inr hm1
          have hzj : z j = 1 ∨ z j = -1 := by
            simp only [Bool.not_eq_true', beq_eq_false_iff_ne] at hj
            rcases (hc j).2 (hball j) with h0 | h1 | hm1
            · exfalso; exact hj h0
            · exact Or.inl h1
            · exact Or.inr hm1
          refine ⟨rfl, hball, i, j, hij, hzi, hzj, fun r hri hrj => ?_⟩
          have hr := hrest r hri hrj
          simpa only [Bool.not_eq_false', beq_iff_eq] using hr
        · right; right
          have hnz_all := (boolWt_eq_zero_iff _).mp hnz0
          refine ⟨rfl, hebch, hbw8, fun i => ⟨(hc i).1, fun hbf => ?_⟩, ?_⟩
          · have hi := hnz_all i
            simp only [hbf, Bool.not_false, Bool.true_and, Bool.not_eq_false', beq_iff_eq] at hi
            exact hi
          · rw [hpar, hbw8]; decide
      · left
        have hz := (normSqInt_l5_true b z).2.mp hnorm
        have hsum : sumInt z = -(boolWt b : Int) := by
          rw [sumInt_congr hz]; exact sumInt_neg_boolWt b
        have hev := inEBCH_even b hebch
        rw [hsum] at hpar
        have hmod4 : boolWt b % 4 = 0 := by omega
        exact ⟨rfl, hebch, hmod4, hz⟩
    · rintro (⟨rfl, hebch, hmod4, hz⟩ | ⟨rfl, hball, i, j, hij, hzi, hzj, hrest⟩ |
              ⟨rfl, hebch, hbw8, hc, hsum0⟩)
      · have hnorm := (normSqInt_l5_true b z).2.mpr hz
        have hsum : sumInt z = -(boolWt b : Int) := by
          rw [sumInt_congr hz]; exact sumInt_neg_boolWt b
        refine ⟨(hl5_iff true b z).mpr ⟨hebch, by rw [hsum]; omega⟩, hnorm⟩
      · have hb_eq : b = fun _ => false := funext hball
        have hbw0 : boolWt b = 0 := (boolWt_eq_zero_iff b).mpr hball
        have hsum : sumInt z = z i + z j := sumInt_eq_two_coords z i j hij hrest
        have hpar : sumInt z % 2 = ((boolWt b / 2 : Nat) : Int) % 2 := by
          rw [hsum, hbw0]; rcases hzi with h1 | h1 <;> rcases hzj with h2 | h2 <;> rw [h1, h2] <;> decide
        have hc' : ∀ r : Fin 32, (b r = true → z r = 0 ∨ z r = -1) ∧
            (b r = false → z r = 0 ∨ z r = 1 ∨ z r = -1) := fun r =>
          ⟨(fun h => by rw [hball r] at h; cases h), (fun _ => by
            by_cases hri : r = i
            · subst hri; exact Or.inr hzi
            · by_cases hrj : r = j
              · subst hrj; exact Or.inr hzj
              · exact Or.inl (hrest r hri hrj))⟩
        have hnz2 : boolWt (fun r => !(b r) && !(z r == 0)) = 2 := by
          apply (boolWt_eq_two_iff _).mpr
          refine ⟨i, j, hij, ?_, ?_, fun r hri hrj => ?_⟩
          · rcases hzi with h1 | h1 <;> simp [hball i, h1]
          · rcases hzj with h2 | h2 <;> simp [hball j, h2]
          · simp [hball r, hrest r hri hrj]
        have heq := normSqInt_l5_false_exact b z hc'
        change normSqInt (l5Vec false b z) = _ at heq
        rw [hbw0, hnz2] at heq
        refine ⟨(hl5_iff false b z).mpr ⟨by rw [hb_eq]; exact zero_inEBCH, hpar⟩, by omega⟩
      · refine ⟨(hl5_iff false b z).mpr ⟨hebch, by rw [hsum0, hbw8]; decide⟩, ?_⟩
        have hc' : ∀ i : Fin 32, (b i = true → z i = 0 ∨ z i = -1) ∧
            (b i = false → z i = 0 ∨ z i = 1 ∨ z i = -1) :=
          fun i => ⟨(hc i).1, fun hbf => Or.inl ((hc i).2 hbf)⟩
        have heq := normSqInt_l5_false_exact b z hc'
        have hnz0 : boolWt (fun i => !(b i) && !(z i == 0)) = 0 :=
          (boolWt_eq_zero_iff _).mpr fun i => by
            rcases Bool.eq_false_or_eq_true (b i) with hbi | hbi
            · simp [hbi]
            · simp [hbi, (hc i).2 hbi]
        change normSqInt (l5Vec false b z) = _ at heq
        rw [hbw8, hnz0] at heq; omega
  · -- (15) Gap-free ball < 32 → 0 ∨ 24
    rintro x ⟨h, b, z, hx, hebch, hpar⟩ hlt
    have hxeq : x = l5Vec h b z := funext hx
    rw [hxeq] at hlt ⊢
    cases h
    · obtain ⟨hc, heq⟩ := (normSqInt_l5_false b z).2 (by change normSqInt (l5Vec false b z) ≤ 32; omega)
      change normSqInt (l5Vec false b z) = _ at heq
      obtain ⟨hev, hne2, hne4⟩ := hebch_dist b hebch
      have hcases : (boolWt b = 0 ∧ boolWt (fun i => !(b i) && !(z i == 0)) = 0) ∨
          (boolWt b = 0 ∧ boolWt (fun i => !(b i) && !(z i == 0)) = 1) ∨
          (boolWt b = 6 ∧ boolWt (fun i => !(b i) && !(z i == 0)) = 0) := by omega
      rcases hcases with ⟨hbw0, hnz0⟩ | ⟨hbw0, hnz1⟩ | ⟨hbw6, hnz0⟩
      · left; omega
      · exfalso
        have hball := (boolWt_eq_zero_iff b).mp hbw0
        have hnz_eq : (fun i : Fin 32 => !(b i) && !(z i == 0)) = (fun i => !(z i == 0)) := by
          funext i; simp [hball i]
        rw [hnz_eq] at hnz1
        obtain ⟨i, hi, hrest⟩ := (boolWt_eq_one_iff _).mp hnz1
        have hzi : z i = 1 ∨ z i = -1 := by
          simp only [Bool.not_eq_true', beq_eq_false_iff_ne] at hi
          rcases (hc i).2 (hball i) with h0 | h1 | hm1
          · exfalso; exact hi h0
          · exact Or.inl h1
          · exact Or.inr hm1
        have hsum : sumInt z = z i := sumInt_eq_one_coord z i fun r hr => by
          have := hrest r hr; simpa only [Bool.not_eq_false', beq_iff_eq] using this
        rw [hsum, hbw0] at hpar
        rcases hzi with h1 | h1 <;> rw [h1] at hpar <;> omega
      · right; omega
    · exfalso
      have h32 := (normSqInt_l5_true b z).1
      change (32 : Int) ≤ normSqInt (l5Vec true b z) at h32; omega
  · -- (16) Grounded shell counts & ratio
    have hp6 : paritySignCount 6 true = 32 := paritySignCount_eq 6 (by decide) true
    have hp8 : paritySignCount 8 false = 128 := paritySignCount_eq 8 (by decide) false
    have hb32 : binom 32 2 = 496 := by rw [binom_eq_pascal]; decide
    refine ⟨by rw [hwt6, hp6]; decide, by rw [hb32]; decide, by rw [hwt8, hp8]; decide,
      by rw [hmod4_val, hb32, hwt8, hp8]; decide, by rw [hwt6, hp6]; decide, by grind, by grind⟩
  · -- (17) Inclusions & surjective additive homomorphism index tower
    refine ⟨?_, ?_, ?_, ?_, ?_, inEBCH_iff_syndrome_zero, ebchSyndrome_lift,
      ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, by decide⟩
    · -- 16 D_8^4 ⊆ L_5
      rintro x ⟨q, _, hxq⟩
      refine ⟨false, fun _ => false, fun i => 4 * q i, fun i => ?_, zero_inEBCH, ?_⟩
      · unfold l5Vec; simp [hxq i]; omega
      · rw [sumInt_mul_left]
        have hbw : boolWt (fun _ : Fin 32 => false) = 0 := by decide
        rw [hbw]; omega
    · -- 16 φ_{32}(D_8^4) ⊆ L_5
      rintro x ⟨q, _, hxq⟩
      let z : Fin 32 → Int := fun i =>
        4 * phi8 (block8Of32 q ⟨i.val / 8, by omega⟩) ⟨i.val % 8, by omega⟩
      refine ⟨false, fun _ => false, z, fun i => ?_, zero_inEBCH, ?_⟩
      · unfold l5Vec; dsimp only [z]
        have hi : (⟨8 * (i.val / 8) + i.val % 8, by omega⟩ : Fin 32) = i :=
          Fin.ext (show 8 * (i.val / 8) + i.val % 8 = i.val by omega)
        have hxi := hxq ⟨i.val / 8, by omega⟩ ⟨i.val % 8, by omega⟩
        rw [hi] at hxi; rw [hxi]; simp; omega
      · dsimp only [z]; rw [sumInt_mul_left]
        have hbw : boolWt (fun _ : Fin 32 => false) = 0 := by decide
        rw [hbw]; omega
    · -- inL5Stage1 ↔ l5Stage1Bits = 0
      intro x
      constructor
      · intro hx; funext i; unfold l5Stage1Bits; rw [hx i]; rfl
      · intro h i; exact bne_eq_false_iff_eq.mp (congrFun h i)
    · -- l5Stage1Bits additive homomorphism
      intro u v i
      unfold l5Stage1Bits
      have hlin : (u i.succ - v i.succ) - (u 0 - v 0) = (u i.succ - u 0) - (v i.succ - v 0) := by omega
      rw [hlin]; exact int_mod2_sub_bne _ _
    · -- l5Stage1Bits surjective
      intro s
      let x : Fin 32 → Int := fun k =>
        match k with
        | ⟨0, _⟩ => 0
        | ⟨m + 1, hm⟩ => if s ⟨m, Nat.lt_of_succ_lt_succ hm⟩ then 1 else 0
      refine ⟨x, ?_⟩
      funext i
      unfold l5Stage1Bits
      change (((if s i then (1 : Int) else 0) - 0) % 2 != 0) = s i
      cases s i <;> decide
    · -- inL5Stage1 → (inL5Stage2 ↔ ebchSyndrome (l5ExtractB x) = 0)
      intro x hx
      rw [← inEBCH_iff_syndrome_zero]
      constructor
      · rintro ⟨h', b', z', heq, hebch⟩
        have hd := l5Stage1_decomp x hx
        have hEq : ∀ i : Fin 32, l5Vec (x 0 % 2 != 0) (l5ExtractB x) (l5ExtractZ x) i =
            l5Vec h' b' z' i := fun i => (hd i).symm.trans (heq i)
        obtain ⟨_, hb, _⟩ := l5Vec_unique _ _ _ _ _ _ hEq
        rw [hb]; exact hebch
      · intro hebch
        exact ⟨x 0 % 2 != 0, l5ExtractB x, l5ExtractZ x, l5Stage1_decomp x hx, hebch⟩
    · -- ebchSyndrome ∘ l5ExtractB additive on inL5Stage1
      intro u v hu hv r
      let hu0 := (u 0 % 2 != 0); let bu := l5ExtractB u; let zu := l5ExtractZ u
      let hv0 := (v 0 % 2 != 0); let bv := l5ExtractB v; let zv := l5ExtractZ v
      have hdu := l5Stage1_decomp u hu
      have hdv := l5Stage1_decomp v hv
      have hsum : (fun k => u k + v k) =
          l5Vec (xor hu0 hv0) (fun k => xor (xor (bu k) (bv k)) (hu0 && hv0))
            (fun k => zu k + zv k + if l5AddCarry hu0 hv0 (bu k) (bv k) then 1 else 0) := by
        funext k; rw [hdu k, hdv k]; exact l5Vec_add_coord hu0 hv0 (bu k) (bv k) (zu k) (zv k)
      rw [hsum, (l5Extract_l5Vec _ _ _).2.1]
      rw [ebchSyndrome_xor, ebchSyndrome_xor]
      rcases Bool.eq_false_or_eq_true (hu0 && hv0) with hhh | hhh
      · rw [hhh]
        have h1 := (inEBCH_iff_syndrome_zero (fun _ => true)).mp one_inEBCH
        rw [congrFun h1 r]; simp; rfl
      · rw [hhh, ebchSyndrome_zero]; simp; rfl
    · -- ebchSyndrome ∘ l5ExtractB surjective on inL5Stage1
      intro s
      let x := l5Vec false (ebchSyndromeLift s) (fun _ => 0)
      refine ⟨x, (l5Extract_l5Vec _ _ _).1, ?_⟩
      rw [(l5Extract_l5Vec _ _ _).2.1, ebchSyndrome_lift s]
    · -- inL5Stage2 → (inL5 ↔ l5Stage3Bit = false)
      intro x ⟨h', b', z', hx, hebch⟩
      have hxeq : x = l5Vec h' b' z' := funext hx
      rw [hxeq, hl5_iff]
      unfold l5Stage3Bit
      rw [(l5Extract_l5Vec _ _ _).2.1, (l5Extract_l5Vec _ _ _).2.2]
      constructor
      · rintro ⟨_, hpar⟩
        have hsub : (sumInt z' - ((boolWt b' / 2 : Nat) : Int)) % 2 = 0 := by omega
        rw [hsub]; rfl
      · intro hbit
        have hsub : (sumInt z' - ((boolWt b' / 2 : Nat) : Int)) % 2 = 0 := bne_eq_false_iff_eq.mp hbit
        exact ⟨hebch, by omega⟩
    · -- l5Stage3Bit additive on inL5Stage2
      rintro u v ⟨hu0, bu, zu, hu, hebchu⟩ ⟨hv0, bv, zv, hv, hebchv⟩
      have hueq : u = l5Vec hu0 bu zu := funext hu
      have hveq : v = l5Vec hv0 bv zv := funext hv
      have hsum : (fun k => u k + v k) =
          l5Vec (xor hu0 hv0) (fun k => xor (xor (bu k) (bv k)) (hu0 && hv0))
            (fun k => zu k + zv k + if l5AddCarry hu0 hv0 (bu k) (bv k) then 1 else 0) := by
        funext k; rw [hu k, hv k]; exact l5Vec_add_coord hu0 hv0 (bu k) (bv k) (zu k) (zv k)
      unfold l5Stage3Bit
      rw [hsum, hueq, hveq,
          (l5Extract_l5Vec _ _ _).2.1, (l5Extract_l5Vec _ _ _).2.2,
          (l5Extract_l5Vec _ _ _).2.1, (l5Extract_l5Vec _ _ _).2.2,
          (l5Extract_l5Vec _ _ _).2.1, (l5Extract_l5Vec _ _ _).2.2]
      rw [sumInt_add (fun k => zu k + zv k) (fun k => if l5AddCarry hu0 hv0 (bu k) (bv k) then 1 else 0),
          sumInt_add zu zv, sumInt_bool_eq_boolWt]
      have hcarry := boolWt_l5AddCarry hu0 hv0 bu bv
      have hevu := inEBCH_even bu hebchu
      have hevv := inEBCH_even bv hebchv
      have hpar_eq :
          (sumInt zu + sumInt zv + (boolWt (fun k => l5AddCarry hu0 hv0 (bu k) (bv k)) : Int) -
            ((boolWt (fun k => xor (xor (bu k) (bv k)) (hu0 && hv0)) / 2 : Nat) : Int)) % 2 =
          ((sumInt zu - ((boolWt bu / 2 : Nat) : Int)) -
            (-(sumInt zv - ((boolWt bv / 2 : Nat) : Int)))) % 2 := by
        rcases Bool.eq_false_or_eq_true (hu0 && hv0) with hhh | hhh
        · rw [hhh] at hcarry ⊢
          simp only [↓reduceIte] at hcarry; omega
        · rw [hhh] at hcarry ⊢
          simp only [Bool.false_eq_true, ↓reduceIte] at hcarry; omega
      rw [hpar_eq, int_mod2_sub_bne]
      have hneg : ((-(sumInt zv - ((boolWt bv / 2 : Nat) : Int))) % 2 != 0) =
          ((sumInt zv - ((boolWt bv / 2 : Nat) : Int)) % 2 != 0) := by
        have h : (sumInt zv - ((boolWt bv / 2 : Nat) : Int)) % 2 = 0 ∨
            (sumInt zv - ((boolWt bv / 2 : Nat) : Int)) % 2 = 1 := by omega
        rcases h with h | h
        · have hn : (-(sumInt zv - ((boolWt bv / 2 : Nat) : Int))) % 2 = 0 := by omega
          rw [h, hn]
        · have hn : (-(sumInt zv - ((boolWt bv / 2 : Nat) : Int))) % 2 = 1 := by omega
          rw [h, hn]
      rw [hneg]
    · -- l5Stage3Bit surjective on inL5Stage2
      intro p
      let z : Fin 32 → Int := fun i => if i = 0 ∧ p then 1 else 0
      let x := l5Vec false (fun _ => false) z
      refine ⟨x, ⟨false, fun _ => false, z, fun _ => rfl, zero_inEBCH⟩, ?_⟩
      unfold l5Stage3Bit
      rw [(l5Extract_l5Vec _ _ _).2.1, (l5Extract_l5Vec _ _ _).2.2]
      have hsum : sumInt z = if p then 1 else 0 := by
        rw [sumInt_eq_one_coord z 0 (fun r hr => by dsimp only [z]; simp [hr])]
        dsimp only [z]; simp
      have hbw : boolWt (fun _ : Fin 32 => false) = 0 := by decide
      rw [hsum, hbw]; cases p <;> decide
    · -- Z^{32} / 16 Z^{32} surjective onto (Fin 16)^{32}
      intro r
      refine ⟨fun i => ((r i).val : Int), fun i => ?_⟩
      dsimp only; have hlt := (r i).isLt; omega
    · -- 16 D_8^4 kernel inside 16 Z^{32}
      intro x hx
      constructor
      · rintro ⟨q, hq, hxq⟩ blk
        have hblk : block8Of32 (fun i => x i / 16) blk = block8Of32 q blk := by
          funext r; unfold block8Of32; dsimp only; rw [hxq]; omega
        rw [hblk]; exact hq blk
      · intro hpar
        refine ⟨fun i => x i / 16, hpar, fun i => ?_⟩
        dsimp only; have h16 := hx i; omega
    · -- 16 D_8^4 parity surjective on 16 Z^{32}
      intro s
      let x : Fin 32 → Int := fun i => if i.val % 8 = 0 ∧ s ⟨i.val / 8, by omega⟩ then 16 else 0
      refine ⟨x, fun i => by dsimp only [x]; split <;> omega, fun blk => ?_⟩
      have hsum : sumInt (block8Of32 (fun i => x i / 16) blk) = if s blk then 1 else 0 := by
        rw [sumInt_eq_one_coord _ 0]
        · unfold block8Of32; dsimp only [x]
          have hm : (8 * blk.val + 0) % 8 = 0 := by omega
          have hd : (⟨(8 * blk.val + 0) / 8, by omega⟩ : Fin 4) = blk :=
            Fin.ext (show (8 * blk.val + 0) / 8 = blk.val by omega)
          simp only [Fin.val_zero, hm, true_and, hd]
          cases s blk <;> decide
        · intro r hr
          unfold block8Of32; dsimp only [x]
          have hrnz : r.val ≠ 0 := fun h => hr (Fin.ext h)
          have hrlt := r.isLt
          have hne : r.val % 8 ≠ 0 := by omega
          simp [hne]
      rw [hsum]; cases s blk <;> decide
    · -- 16 φ_{32}(D_8^4) kernel inside 16 Z^{32}
      intro x hx
      constructor
      · rintro ⟨q, hq, hxq⟩ blk
        apply (phi8D8_kernel _).mp
        refine ⟨block8Of32 q blk, hq blk, fun r => ?_⟩
        unfold block8Of32; dsimp only
        have hr := hxq blk r
        rw [hr]; unfold block8Of32; omega
      · intro hbits
        have hblk : ∀ blk : Fin 4, ∃ qblk : Fin 8 → Int, inD8 qblk ∧
            ∀ r : Fin 8, block8Of32 (fun i => x i / 16) blk r = phi8 qblk r :=
          fun blk => (phi8D8_kernel _).mpr (hbits blk)
        let f : Fin 4 → Fin 8 → Int := fun blk => Classical.choose (hblk blk)
        let q : Fin 32 → Int := fun i => f ⟨i.val / 8, by omega⟩ ⟨i.val % 8, by omega⟩
        have hqblk : ∀ blk : Fin 4, block8Of32 q blk = f blk := by
          intro blk; funext r; unfold block8Of32; dsimp only [q]
          have hrlt := r.isLt
          have hd : (⟨(8 * blk.val + r.val) / 8, by omega⟩ : Fin 4) = blk :=
            Fin.ext (show (8 * blk.val + r.val) / 8 = blk.val by omega)
          have hm : (⟨(8 * blk.val + r.val) % 8, by omega⟩ : Fin 8) = r :=
            Fin.ext (show (8 * blk.val + r.val) % 8 = r.val by omega)
          rw [hd, hm]
        refine ⟨q, fun blk => ?_, fun blk r => ?_⟩
        · rw [hqblk blk]; exact (Classical.choose_spec (hblk blk)).1
        · rw [hqblk blk, ← (Classical.choose_spec (hblk blk)).2 r]
          unfold block8Of32; dsimp only
          have h16 := hx ⟨8 * blk.val + r.val, by omega⟩
          omega
    · -- 16 φ_{32}(D_8^4) 20-bit coset map surjective on 16 Z^{32}
      intro s
      have hsurj : ∀ blk : Fin 4, ∃ v : Fin 8 → Int, phi8D8CosetBits v = s blk :=
        fun blk => phi8D8_surjective (s blk).1 (s blk).2
      let f : Fin 4 → Fin 8 → Int := fun blk => Classical.choose (hsurj blk)
      let x : Fin 32 → Int := fun i => 16 * f ⟨i.val / 8, by omega⟩ ⟨i.val % 8, by omega⟩
      refine ⟨x, fun i => by dsimp only [x]; omega, fun blk => ?_⟩
      have hblk : block8Of32 (fun i => x i / 16) blk = f blk := by
        funext r; unfold block8Of32; dsimp only [x]
        have hrlt := r.isLt
        have hd : (⟨(8 * blk.val + r.val) / 8, by omega⟩ : Fin 4) = blk :=
          Fin.ext (show (8 * blk.val + r.val) / 8 = blk.val by omega)
        have hm : (⟨(8 * blk.val + r.val) % 8, by omega⟩ : Fin 8) = r :=
          Fin.ext (show (8 * blk.val + r.val) % 8 = r.val by omega)
        rw [hd, hm]; omega
      rw [hblk]; exact Classical.choose_spec (hsurj blk)

private theorem pairInit2_bounds (b0 b1 : Int) (pp : Bool)
    (hb0l : 0 ≤ b0) (hb0h : b0 ≤ 15) (hb1l : 0 ≤ b1) (hb1h : b1 ≤ 15) :
    let v := pairInit2 b0 b1 pp
    let w := phi2T v.1 v.2
    (v.1 - b0) % 16 = 0 ∧ (v.2 - b1) % 16 = 0 ∧
    (((v.1 - b0) / 16 + (v.2 - b1) / 16) % 2 != 0) = pp ∧
    -16 ≤ w.1 ∧ w.1 ≤ 15 ∧ -16 ≤ w.2 ∧ w.2 ≤ 15 := by
  cases pp
  · simp only [pairInit2, pairInitShifts2, phi2T, ↓reduceIte]
    split
    · refine ⟨by omega, by omega, ?_, by omega, by omega, by omega, by omega⟩
      have h : ((b0 + 16 * -1 - b0) / 16 + (b1 + 16 * -1 - b1) / 16) % 2 = 0 := by omega
      rw [h]; rfl
    · refine ⟨by omega, by omega, ?_, by omega, by omega, by omega, by omega⟩
      have h : ((b0 + 16 * 0 - b0) / 16 + (b1 + 16 * 0 - b1) / 16) % 2 = 0 := by omega
      rw [h]; rfl
  · simp only [pairInit2, pairInitShifts2, phi2T, Bool.true_eq_false, ↓reduceIte]
    split
    · refine ⟨by omega, by omega, ?_, by omega, by omega, by omega, by omega⟩
      have h : ((b0 + 16 * 0 - b0) / 16 + (b1 + 16 * -1 - b1) / 16) % 2 = 1 := by omega
      rw [h]; rfl
    · refine ⟨by omega, by omega, ?_, by omega, by omega, by omega, by omega⟩
      have h : ((b0 + 16 * -1 - b0) / 16 + (b1 + 16 * 0 - b1) / 16) % 2 = 1 := by omega
      rw [h]; rfl

private theorem phi8D8CosetBits_sub (u v : Fin 8 → Int) :
    phi8D8CosetBits (fun r => u r - v r) =
      (fun j => xor ((phi8D8CosetBits u).1 j) ((phi8D8CosetBits v).1 j),
       xor (phi8D8CosetBits u).2 (phi8D8CosetBits v).2) := by
  dsimp only [phi8D8CosetBits]
  apply Prod.ext
  · funext j
    dsimp only
    have hlin : (u ⟨2 * j.val, by omega⟩ - v ⟨2 * j.val, by omega⟩) +
        (u ⟨2 * j.val + 1, by omega⟩ - v ⟨2 * j.val + 1, by omega⟩) =
        (u ⟨2 * j.val, by omega⟩ + u ⟨2 * j.val + 1, by omega⟩) -
        (v ⟨2 * j.val, by omega⟩ + v ⟨2 * j.val + 1, by omega⟩) := by omega
    rw [hlin]
    exact int_mod2_sub_bne _ _
  · dsimp only
    have hlin : (u ⟨1, by decide⟩ - v ⟨1, by decide⟩) +
        (u ⟨3, by decide⟩ - v ⟨3, by decide⟩) +
        (u ⟨5, by decide⟩ - v ⟨5, by decide⟩) +
        (u ⟨7, by decide⟩ - v ⟨7, by decide⟩) =
        (u ⟨1, by decide⟩ + u ⟨3, by decide⟩ + u ⟨5, by decide⟩ + u ⟨7, by decide⟩) -
        (v ⟨1, by decide⟩ + v ⟨3, by decide⟩ + v ⟨5, by decide⟩ + v ⟨7, by decide⟩) := by omega
    rw [hlin]
    exact int_mod2_sub_bne _ _

private theorem phi8D8CosetBits_phi8 (q : Fin 8 → Int) :
    phi8D8CosetBits (phi8 q) = (fun _ => false, sumInt q % 2 != 0) := by
  have hP := phi8_eval q
  unfold phi8D8CosetBits
  apply Prod.ext
  · funext j
    match j with
    | ⟨0, _⟩ =>
        change ((phi8 q ⟨0, by decide⟩ + phi8 q ⟨1, by decide⟩) % 2 != 0) = false
        rw [hP.1, hP.2.1, even_diff_plus_sum]; rfl
    | ⟨1, _⟩ =>
        change ((phi8 q ⟨2, by decide⟩ + phi8 q ⟨3, by decide⟩) % 2 != 0) = false
        rw [hP.2.2.1, hP.2.2.2.1, even_diff_plus_sum]; rfl
    | ⟨2, _⟩ =>
        change ((phi8 q ⟨4, by decide⟩ + phi8 q ⟨5, by decide⟩) % 2 != 0) = false
        rw [hP.2.2.2.2.1, hP.2.2.2.2.2.1, even_diff_plus_sum]; rfl
    | ⟨3, _⟩ =>
        change ((phi8 q ⟨6, by decide⟩ + phi8 q ⟨7, by decide⟩) % 2 != 0) = false
        rw [hP.2.2.2.2.2.2.1, hP.2.2.2.2.2.2.2, even_diff_plus_sum]; rfl
  · rw [hP.2.1, hP.2.2.2.1, hP.2.2.2.2.2.1, hP.2.2.2.2.2.2.2, sumInt8_unfold]
    have heq : (q ⟨0, by decide⟩ + q ⟨1, by decide⟩) + (q ⟨2, by decide⟩ + q ⟨3, by decide⟩) +
        (q ⟨4, by decide⟩ + q ⟨5, by decide⟩) + (q ⟨6, by decide⟩ + q ⟨7, by decide⟩) =
        q ⟨0, by decide⟩ + q ⟨1, by decide⟩ + q ⟨2, by decide⟩ + q ⟨3, by decide⟩ +
        q ⟨4, by decide⟩ + q ⟨5, by decide⟩ + q ⟨6, by decide⟩ + q ⟨7, by decide⟩ := by omega
    rw [heq]

theorem thm_u1_2_phi_d8_quotient_single_flip :
    (∀ q : Fin 8 → Int, ∀ r : Fin 8, phi8T (phi8 q) r = 2 * q r) ∧
    (∀ v : Fin 8 → Int, normSqInt (phi8T v) = 2 * normSqInt v) ∧
    (∀ v : Fin 8 → Int, in16Phi8D8 (fun r => 16 * v r) ↔ inPhi8D8 v) ∧
    (∀ v : Fin 8 → Int, inPhi8D8 v ↔ phi8D8CosetBits v = (fun _ => false, false)) ∧
    (∀ u v : Fin 8 → Int,
      phi8D8CosetBits (fun r => u r - v r) =
        (fun j => xor ((phi8D8CosetBits u).1 j) ((phi8D8CosetBits v).1 j),
         xor (phi8D8CosetBits u).2 (phi8D8CosetBits v).2)) ∧
    (∀ u v : Fin 8 → Int, inPhi8D8 (fun r => u r - v r) ↔ phi8D8CosetBits u = phi8D8CosetBits v) ∧
    (∀ q : Fin 8 → Int, phi8D8CosetBits (phi8 q) = (fun _ => false, sumInt q % 2 != 0)) ∧
    (∀ (pp : Fin 4 → Bool) (p : Bool), ∃ v : Fin 8 → Int, phi8D8CosetBits v = (pp, p)) ∧
    (∀ (b0 b1 : Int) (pp : Bool), 0 ≤ b0 → b0 ≤ 15 → 0 ≤ b1 → b1 ≤ 15 →
      let v := pairInit2 b0 b1 pp
      let w := phi2T v.1 v.2
      (v.1 - b0) % 16 = 0 ∧ (v.2 - b1) % 16 = 0 ∧
      (((v.1 - b0) / 16 + (v.2 - b1) / 16) % 2 != 0) = pp ∧
      -16 ≤ w.1 ∧ w.1 ≤ 15 ∧ -16 ≤ w.2 ∧ w.2 ≤ 15) ∧
    (∀ (v : Fin 8 → Int), (∀ r : Fin 8, -16 ≤ phi8T v r ∧ phi8T v r ≤ 15) →
      (∀ q : Fin 8 → Int, normSqInt v ≤ normSqInt (fun r => v r - 16 * phi8 q r)) ∧
      (∀ rStar : Fin 8, (∀ r : Fin 8, Int.natAbs (phi8T v r) ≤ Int.natAbs (phi8T v rStar)) →
        ¬ inD8 (singleFlipQ (phi8T v) rStar) ∧
        ∀ q : Fin 8 → Int, ¬ inD8 q →
          normSqInt (fun r => v r - 16 * phi8 (singleFlipQ (phi8T v) rStar) r) ≤
            normSqInt (fun r => v r - 16 * phi8 q r))) ∧
    (∀ pInit : Bool,
      ((if xor false pInit = false then (1 : Rat) else 0) +
       (if xor true pInit = false then (1 : Rat) else 0)) / 2 = (1 / 2 : Rat)) := by
  have hnorm2 := normSqInt_phi8T
  have hcoset_iff : ∀ u v : Fin 8 → Int,
      inPhi8D8 (fun r => u r - v r) ↔ phi8D8CosetBits u = phi8D8CosetBits v := by
    intro u v
    rw [phi8D8_kernel, phi8D8CosetBits_sub]
    constructor
    · intro h
      have h1 : ∀ j : Fin 4, xor ((phi8D8CosetBits u).1 j) ((phi8D8CosetBits v).1 j) = false :=
        fun j => congrFun (congrArg Prod.fst h) j
      have h2 : xor (phi8D8CosetBits u).2 (phi8D8CosetBits v).2 = false :=
        congrArg Prod.snd h
      apply Prod.ext
      · funext j
        have hj := h1 j
        rcases Bool.eq_false_or_eq_true ((phi8D8CosetBits u).1 j) with hu | hu <;>
          rcases Bool.eq_false_or_eq_true ((phi8D8CosetBits v).1 j) with hv | hv <;>
          simp [hu, hv] at hj ⊢
      · rcases Bool.eq_false_or_eq_true (phi8D8CosetBits u).2 with hu | hu <;>
          rcases Bool.eq_false_or_eq_true (phi8D8CosetBits v).2 with hv | hv <;>
          simp [hu, hv] at h2 ⊢
    · intro h
      rw [h]
      apply Prod.ext
      · funext j; change xor ((phi8D8CosetBits v).1 j) ((phi8D8CosetBits v).1 j) = false
        rcases Bool.eq_false_or_eq_true ((phi8D8CosetBits v).1 j) with hv | hv <;> simp [hv]
      · change xor (phi8D8CosetBits v).2 (phi8D8CosetBits v).2 = false
        rcases Bool.eq_false_or_eq_true (phi8D8CosetBits v).2 with hv | hv <;> simp [hv]
  refine ⟨phi8T_phi8_eq, normSqInt_phi8T, ?_, phi8D8_kernel, phi8D8CosetBits_sub, hcoset_iff,
    phi8D8CosetBits_phi8, phi8D8_surjective, pairInit2_bounds, ?_, ?_⟩
  · -- 16 Z^8 / 16 φ_8(D_8) ≅ Z^8 / φ_8(D_8)
    intro v
    constructor
    · rintro ⟨q, hq, hveq⟩
      refine ⟨q, hq, fun r => ?_⟩
      have hr : 16 * v r = 16 * phi8 q r := hveq r
      omega
    · rintro ⟨q, hq, hveq⟩
      refine ⟨q, hq, fun r => ?_⟩
      change 16 * v r = 16 * phi8 q r
      rw [hveq r]
  · -- Universal algebraic 8D single-flip Voronoi optimality
    intro v hw
    have hphi_lin : ∀ (q : Fin 8 → Int) (r : Fin 8),
        phi8T (fun i => v i - 16 * phi8 q i) r = phi8T v r - 32 * q r := by
      intro q r
      have hTv := phi8T_eval v
      have hTl := phi8T_eval (fun i => v i - 16 * phi8 q i)
      have hP := phi8_eval q
      match r with
      | ⟨0, _⟩ => rw [hTl.1, hTv.1, hP.1, hP.2.1]; omega
      | ⟨1, _⟩ => rw [hTl.2.1, hTv.2.1, hP.1, hP.2.1]; omega
      | ⟨2, _⟩ => rw [hTl.2.2.1, hTv.2.2.1, hP.2.2.1, hP.2.2.2.1]; omega
      | ⟨3, _⟩ => rw [hTl.2.2.2.1, hTv.2.2.2.1, hP.2.2.1, hP.2.2.2.1]; omega
      | ⟨4, _⟩ => rw [hTl.2.2.2.2.1, hTv.2.2.2.2.1, hP.2.2.2.2.1, hP.2.2.2.2.2.1]; omega
      | ⟨5, _⟩ => rw [hTl.2.2.2.2.2.1, hTv.2.2.2.2.2.1, hP.2.2.2.2.1, hP.2.2.2.2.2.1]; omega
      | ⟨6, _⟩ => rw [hTl.2.2.2.2.2.2.1, hTv.2.2.2.2.2.2.1, hP.2.2.2.2.2.2.1, hP.2.2.2.2.2.2.2]; omega
      | ⟨7, _⟩ => rw [hTl.2.2.2.2.2.2.2, hTv.2.2.2.2.2.2.2, hP.2.2.2.2.2.2.1, hP.2.2.2.2.2.2.2]; omega
    constructor
    · intro q
      have h2 := hnorm2 v
      have h2q := hnorm2 (fun i => v i - 16 * phi8 q i)
      suffices normSqInt (phi8T v) ≤ normSqInt (phi8T (fun i => v i - 16 * phi8 q i)) by omega
      rw [normSqInt8_unfold, normSqInt8_unfold]
      have hc : ∀ r : Fin 8,
          phi8T v r * phi8T v r ≤
            phi8T (fun i => v i - 16 * phi8 q i) r * phi8T (fun i => v i - 16 * phi8 q i) r := by
        intro r
        rw [hphi_lin q r]
        exact one_coord_voronoi_nonneg (phi8T v r) (q r) (hw r).1 (hw r).2
      have c0 := hc ⟨0, by decide⟩; have c1 := hc ⟨1, by decide⟩
      have c2 := hc ⟨2, by decide⟩; have c3 := hc ⟨3, by decide⟩
      have c4 := hc ⟨4, by decide⟩; have c5 := hc ⟨5, by decide⟩
      have c6 := hc ⟨6, by decide⟩; have c7 := hc ⟨7, by decide⟩
      omega
    · intro rStar hmax
      have hsf_sum : sumInt (singleFlipQ (phi8T v) rStar) =
          if 0 ≤ phi8T v rStar then 1 else -1 := by
        rw [sumInt8_unfold]
        unfold singleFlipQ
        match rStar with
        | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ | ⟨4, _⟩ | ⟨5, _⟩ | ⟨6, _⟩ | ⟨7, _⟩ =>
            simp
      constructor
      · -- singleFlipQ has odd sum (±1), so ¬ inD8
        unfold inD8
        rw [hsf_sum]
        split <;> omega
      · intro q hqOdd
        -- Compare via 2 * normSqInt = normSqInt (phi8T ...)
        have h2s := hnorm2 (fun i => v i - 16 * phi8 (singleFlipQ (phi8T v) rStar) i)
        have h2q := hnorm2 (fun i => v i - 16 * phi8 q i)
        suffices
            normSqInt (phi8T (fun i => v i - 16 * phi8 (singleFlipQ (phi8T v) rStar) i)) ≤
            normSqInt (phi8T (fun i => v i - 16 * phi8 q i)) by omega
        -- Exact value of single-flip normSq in rotated space:
        -- normSqInt (phi8T v) + (1024 - 64 * |w rStar|)
        have hsf_val :
            normSqInt (phi8T (fun i => v i - 16 * phi8 (singleFlipQ (phi8T v) rStar) i)) =
              normSqInt (phi8T v) + (1024 - 64 * (Int.natAbs (phi8T v rStar) : Int)) := by
          rw [normSqInt8_unfold, normSqInt8_unfold]
          have hstep : ∀ r : Fin 8,
              phi8T (fun i => v i - 16 * phi8 (singleFlipQ (phi8T v) rStar) i) r =
                phi8T v r - 32 * singleFlipQ (phi8T v) rStar r := hphi_lin _
          rw [hstep ⟨0, by decide⟩, hstep ⟨1, by decide⟩, hstep ⟨2, by decide⟩, hstep ⟨3, by decide⟩,
              hstep ⟨4, by decide⟩, hstep ⟨5, by decide⟩, hstep ⟨6, by decide⟩, hstep ⟨7, by decide⟩]
          unfold singleFlipQ
          have habs : (Int.natAbs (phi8T v rStar) : Int) =
              if 0 ≤ phi8T v rStar then phi8T v rStar else -(phi8T v rStar) := by
            split <;> omega
          rw [habs]
          by_cases h0 : 0 ≤ phi8T v rStar
          · simp only [h0, ↓reduceIte]
            match rStar with
            | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ | ⟨4, _⟩ | ⟨5, _⟩ | ⟨6, _⟩ | ⟨7, _⟩ =>
                simp; grind
          · simp only [h0, ↓reduceIte]
            match rStar with
            | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ | ⟨4, _⟩ | ⟨5, _⟩ | ⟨6, _⟩ | ⟨7, _⟩ =>
                simp; grind
        rw [hsf_val]
        -- Since q is odd (¬ inD8 q), at least one coordinate r0 has q r0 ≠ 0!
        have hex : ∃ r0 : Fin 8, q r0 ≠ 0 := Classical.byContradiction fun hall => by
          apply hqOdd
          unfold inD8
          rw [sumInt8_unfold]
          have hz : ∀ r : Fin 8, q r = 0 := fun r =>
            Classical.byContradiction fun hne => hall ⟨r, hne⟩
          rw [hz ⟨0, by decide⟩, hz ⟨1, by decide⟩, hz ⟨2, by decide⟩, hz ⟨3, by decide⟩,
              hz ⟨4, by decide⟩, hz ⟨5, by decide⟩, hz ⟨6, by decide⟩, hz ⟨7, by decide⟩]
          omega
        rcases hex with ⟨r0, hr0⟩
        rw [normSqInt8_unfold, normSqInt8_unfold]
        have hc : ∀ r : Fin 8,
            phi8T v r * phi8T v r ≤
              phi8T (fun i => v i - 16 * phi8 q i) r * phi8T (fun i => v i - 16 * phi8 q i) r := by
          intro r; rw [hphi_lin q r]
          exact one_coord_voronoi_nonneg (phi8T v r) (q r) (hw r).1 (hw r).2
        have hnz : phi8T v r0 * phi8T v r0 + (1024 - 64 * (Int.natAbs (phi8T v r0) : Int)) ≤
            phi8T (fun i => v i - 16 * phi8 q i) r0 * phi8T (fun i => v i - 16 * phi8 q i) r0 := by
          rw [hphi_lin q r0]
          exact one_coord_voronoi_nonzero (phi8T v r0) (q r0) (hw r0).1 (hw r0).2 hr0
        have hmax0 : (Int.natAbs (phi8T v r0) : Int) ≤ (Int.natAbs (phi8T v rStar) : Int) :=
          Int.ofNat_le.mpr (hmax r0)
        have c0 := hc ⟨0, by decide⟩; have c1 := hc ⟨1, by decide⟩
        have c2 := hc ⟨2, by decide⟩; have c3 := hc ⟨3, by decide⟩
        have c4 := hc ⟨4, by decide⟩; have c5 := hc ⟨5, by decide⟩
        have c6 := hc ⟨6, by decide⟩; have c7 := hc ⟨7, by decide⟩
        match r0 with
        | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ | ⟨4, _⟩ | ⟨5, _⟩ | ⟨6, _⟩ | ⟨7, _⟩ => omega
  · intro pInit
    cases pInit <;> grind

/-! ### Group 2 (`U2.1`) Proofs -/

theorem thm_u2_1_three_scale_trichotomy {d : Nat}
    (w η : Fin d → Rat) (α : Rat)
    (hα : 0 < α) (hw : 0 < normSq w) (hη : 0 < normSq η) (horth : dot w η = 0) :
    let w_hat : Fin d → Rat := fun i => α * w i + η i
    let ν2 : Rat := normSq η / normSq w
    let γ_mmse : Rat := α / (α * α + ν2)
    let γ_unb : Rat := 1 / α
    (∀ γ : Rat, distSq w (fun i => γ * w_hat i) / normSq w = relMSE α ν2 γ) ∧
    (∀ γ : Rat, relMSE α ν2 γ_mmse ≤ relMSE α ν2 γ) ∧
    relMSE α ν2 γ_mmse = ν2 / (α * α + ν2) ∧
    relMSE α ν2 γ_unb = ν2 / (α * α) ∧
    (γ_mmse * γ_mmse < 1 / (α * α + ν2) ∧ 1 / (α * α + ν2) < γ_unb * γ_unb) ∧
    (∀ γ_norm : Rat, 0 < γ_norm → γ_norm * γ_norm = 1 / (α * α + ν2) →
      γ_mmse < γ_norm ∧ γ_norm < γ_unb ∧
      relMSE α ν2 γ_mmse < relMSE α ν2 γ_norm ∧
      relMSE α ν2 γ_norm < relMSE α ν2 γ_unb) ∧
    (∀ ε : Rat, 0 < ε → ε < 1 →
      (1 - ε) / ((1 - ε) * (1 - ε) + ε * (1 - ε)) = 1 ∧
      relMSE (1 - ε) (ε * (1 - ε)) 1 = ε ∧
      relMSE (1 - ε) (ε * (1 - ε)) (1 / (1 - ε)) = ε / (1 - ε)) := by
  intro w_hat ν2 γ_mmse γ_unb
  have hν : 0 < ν2 := rat_div_pos hη hw
  have hα2 : 0 < α * α := Rat.mul_pos hα hα
  have hden : 0 < α * α + ν2 := by grind
  have hden_ne : α * α + ν2 ≠ 0 := by grind
  have hα_ne : α ≠ 0 := by grind
  have hw_ne : normSq w ≠ 0 := by grind
  have hrel_id : ∀ γ : Rat, distSq w (fun i => γ * w_hat i) / normSq w = relMSE α ν2 γ := by
    intro γ
    have hdiff : (fun i => w i - γ * w_hat i) = (fun i => (1 - γ * α) * w i - γ * η i) := by
      funext i; simp only [w_hat]; grind
    unfold distSq relMSE
    rw [hdiff, normSq_sub, normSq_scale, normSq_scale, dot_scale_left, dot_scale_right, horth]
    rw [rat_div_eq_iff hw_ne]
    have hνw : ν2 * normSq w = normSq η := by
      rw [Rat.mul_comm]; exact rat_mul_div_cancel hw_ne
    grind
  have hquad : ∀ γ : Rat,
      relMSE α ν2 γ = (α * α + ν2) * (γ * γ) - 2 * α * γ + 1 := by
    intro γ; unfold relMSE; grind
  have hmin : ∀ γ : Rat, relMSE α ν2 γ_mmse ≤ relMSE α ν2 γ := by
    intro γ
    rw [hquad γ_mmse, hquad γ]
    have h1 := quad_vertex_min (α * α + ν2) α 1 γ hden
    have h2 := quad_vertex_attained (α * α + ν2) α 1 hden_ne
    change (α * α + ν2) * (γ_mmse * γ_mmse) - 2 * α * γ_mmse + 1 ≤ _
    rw [h2]; exact h1
  have hval_mmse : relMSE α ν2 γ_mmse = ν2 / (α * α + ν2) := by
    rw [hquad γ_mmse, quad_vertex_attained (α * α + ν2) α 1 hden_ne]
    rw [rat_eq_div_iff hden_ne]
    have hcan : (α * α / (α * α + ν2)) * (α * α + ν2) = α * α := by
      rw [Rat.mul_comm]; exact rat_mul_div_cancel hden_ne
    grind
  have hval_unb : relMSE α ν2 γ_unb = ν2 / (α * α) := by
    unfold relMSE γ_unb
    have h1 : (1 / α) * α = 1 := by rw [Rat.mul_comm]; exact rat_mul_div_cancel hα_ne
    rw [h1]
    rw [rat_eq_div_iff (by grind)]
    have h2 : ((1 - 1) * (1 - 1) + (1 / α) * (1 / α) * ν2) * (α * α) =
        ((1 / α) * α) * ((1 / α) * α) * ν2 := by grind
    rw [h2, h1]; grind
  have hsq1 : γ_mmse * γ_mmse < 1 / (α * α + ν2) := by
    rw [rat_lt_div_iff hden]
    have h1 : (α / (α * α + ν2)) * (α * α + ν2) = α := by
      rw [Rat.mul_comm]; exact rat_mul_div_cancel hden_ne
    have h2 : γ_mmse * γ_mmse * (α * α + ν2) = (α * α) / (α * α + ν2) := by
      rw [rat_eq_div_iff hden_ne]
      have : γ_mmse * γ_mmse * (α * α + ν2) * (α * α + ν2) =
          (γ_mmse * (α * α + ν2)) * (γ_mmse * (α * α + ν2)) := by grind
      rw [this, h1]
    rw [h2, rat_div_lt_iff hden]; grind
  have hsq2 : 1 / (α * α + ν2) < γ_unb * γ_unb := by
    rw [rat_div_lt_iff hden]
    have h1 : (1 / α) * α = 1 := by rw [Rat.mul_comm]; exact rat_mul_div_cancel hα_ne
    have h2 : γ_unb * γ_unb * (α * α) = 1 := by
      have : γ_unb * γ_unb * (α * α) = ((1 / α) * α) * ((1 / α) * α) := by grind
      rw [this, h1]; grind
    have hg : 0 < γ_unb := rat_div_pos (by grind) hα
    have hpos_gu : 0 < γ_unb * γ_unb := Rat.mul_pos hg hg
    have hmul : 0 < γ_unb * γ_unb * ν2 := Rat.mul_pos hpos_gu hν
    grind
  refine ⟨hrel_id, hmin, hval_mmse, hval_unb, ⟨hsq1, hsq2⟩, ?_, ?_⟩
  · intro γ_norm hgn_pos hgn_sq
    have hgm_pos : 0 < γ_mmse := rat_div_pos hα hden
    have hgu_pos : 0 < γ_unb := rat_div_pos (by grind) hα
    have hord1 : γ_mmse < γ_norm := (rat_sq_lt_sq_of_pos hgm_pos hgn_pos).mpr (by rw [hgn_sq]; exact hsq1)
    have hord2 : γ_norm < γ_unb := (rat_sq_lt_sq_of_pos hgn_pos hgu_pos).mpr (by rw [hgn_sq]; exact hsq2)
    have hmse_id : ∀ γ : Rat, relMSE α ν2 γ =
        (α * α + ν2) * ((γ - γ_mmse) * (γ - γ_mmse)) + (1 - (α * α) / (α * α + ν2)) := by
      intro γ
      rw [hquad γ]
      exact quad_vertex_identity (α * α + ν2) α 1 γ hden_ne
    have hmse1 : relMSE α ν2 γ_mmse < relMSE α ν2 γ_norm := by
      rw [hmse_id γ_mmse, hmse_id γ_norm]
      have hpos : 0 < (α * α + ν2) * ((γ_norm - γ_mmse) * (γ_norm - γ_mmse)) :=
        Rat.mul_pos hden (sq_pos_of_ne_zero (by grind))
      grind
    have hmse2 : relMSE α ν2 γ_norm < relMSE α ν2 γ_unb := by
      rw [hmse_id γ_norm, hmse_id γ_unb]
      have hpos1 : 0 < γ_norm - γ_mmse := by grind
      have hpos2 : 0 < γ_unb - γ_mmse := by grind
      have hlt : (γ_norm - γ_mmse) * (γ_norm - γ_mmse) < (γ_unb - γ_mmse) * (γ_unb - γ_mmse) :=
        (rat_sq_lt_sq_of_pos hpos1 hpos2).mp (by grind)
      have hmul : 0 < (α * α + ν2) * ((γ_unb - γ_mmse) * (γ_unb - γ_mmse) -
          (γ_norm - γ_mmse) * (γ_norm - γ_mmse)) := Rat.mul_pos hden (by grind)
      grind
    exact ⟨hord1, hord2, hmse1, hmse2⟩
  · intro ε hε0 hε1
    have h1me : 0 < 1 - ε := by grind
    have h1me_ne : 1 - ε ≠ 0 := by grind
    refine ⟨?_, ?_, ?_⟩
    · rw [rat_div_eq_iff (by grind)]; grind
    · unfold relMSE; grind
    · unfold relMSE
      have hc : (1 / (1 - ε)) * (1 - ε) = 1 := by rw [Rat.mul_comm]; exact rat_mul_div_cancel h1me_ne
      rw [hc, rat_eq_div_iff h1me_ne]
      have h2 : ((1 - 1) * (1 - 1) + (1 / (1 - ε)) * (1 / (1 - ε)) * (ε * (1 - ε))) * (1 - ε) =
          ((1 / (1 - ε)) * (1 - ε)) * ((1 / (1 - ε)) * (1 - ε)) * ε := by grind
      rw [h2, hc]; grind

theorem thm_u2_1_rmsnorm_selective_exemption_iff
    (α ν2 αS : Rat) (hα : 0 < α) (hν : 0 < ν2) (hαS0 : 0 < αS) (hαS1 : αS < 1) :
    (rmsBulkGainExSq α ν2 αS < rmsBulkGainUnifSq α ν2 ↔ α * α + ν2 < 1) ∧
    (rmsBulkGainUnifSq α ν2 < rmsBulkGainExSq α ν2 αS ↔ 1 < α * α + ν2) ∧
    (α * α + ν2 < 1 → ∀ αS2 : Rat, αS < αS2 → αS2 < 1 →
      rmsBulkGainExSq α ν2 αS2 < rmsBulkGainExSq α ν2 αS) ∧
    rmsBulkGainSinkScaledSq α ν2 αS (α * α + ν2) = rmsBulkGainUnifSq α ν2 := by
  have hα2 : 0 < α * α := Rat.mul_pos hα hα
  have hM : 0 < α * α + ν2 := by grind
  have hD : 0 < αS + (1 - αS) * (α * α + ν2) := by
    have : 0 < (1 - αS) * (α * α + ν2) := Rat.mul_pos (by grind) hM
    grind
  have hcmp : ∀ d1 d2 : Rat, 0 < d1 → 0 < d2 →
      ((α * α) / d1 < (α * α) / d2 ↔ d2 < d1) := by
    intro d1 d2 hd1 hd2
    rw [rat_div_lt_iff hd1]
    have hmul : ((α * α) / d2) * d1 = ((α * α) * d1) / d2 := by
      rw [Rat.div_def, Rat.div_def]; grind
    rw [hmul, rat_lt_div_iff hd2]
    constructor
    · intro h
      exact Classical.byContradiction fun hle => by
        have : 0 ≤ (α * α) * (d2 - d1) := Rat.mul_nonneg (by grind) (by grind)
        grind
    · intro h
      have : 0 < (α * α) * (d1 - d2) := Rat.mul_pos hα2 (by grind)
      grind
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold rmsBulkGainExSq rmsBulkGainUnifSq
    rw [hcmp _ _ hD hM]
    have hdiff : (αS + (1 - αS) * (α * α + ν2)) - (α * α + ν2) = αS * (1 - (α * α + ν2)) := by grind
    constructor
    · intro h
      exact Classical.byContradiction fun hge => by
        have : 0 ≤ αS * (α * α + ν2 - 1) := Rat.mul_nonneg (by grind) (by grind)
        grind
    · intro h
      have : 0 < αS * (1 - (α * α + ν2)) := Rat.mul_pos hαS0 (by grind)
      grind
  · unfold rmsBulkGainExSq rmsBulkGainUnifSq
    rw [hcmp _ _ hM hD]
    have hdiff : (α * α + ν2) - (αS + (1 - αS) * (α * α + ν2)) = αS * ((α * α + ν2) - 1) := by grind
    constructor
    · intro h
      exact Classical.byContradiction fun hle => by
        have : 0 ≤ αS * (1 - (α * α + ν2)) := Rat.mul_nonneg (by grind) (by grind)
        grind
    · intro h
      have : 0 < αS * ((α * α + ν2) - 1) := Rat.mul_pos hαS0 (by grind)
      grind
  · intro hlt1 αS2 hαS12 hαS21
    have hD2 : 0 < αS2 + (1 - αS2) * (α * α + ν2) := by
      have : 0 < (1 - αS2) * (α * α + ν2) := Rat.mul_pos (by grind) hM
      grind
    unfold rmsBulkGainExSq
    rw [hcmp _ _ hD2 hD]
    have hpos : 0 < (αS2 - αS) * (1 - (α * α + ν2)) := Rat.mul_pos (by grind) (by grind)
    grind
  · unfold rmsBulkGainSinkScaledSq rmsBulkGainUnifSq
    have heq : αS * (α * α + ν2) + (1 - αS) * (α * α + ν2) = α * α + ν2 := by grind
    rw [heq]

theorem thm_u2_1_two_layer_guarded_and_r4_counterexample {d : Nat}
    (y_sig y_noise : Fin d → Rat) (ε σ1_sq s2_mse : Rat)
    (hy : 0 < normSq y_sig) (horth : dot y_sig y_noise = 0)
    (hratio : normSq y_noise / normSq y_sig = σ1_sq)
    (hε0 : 0 < ε) (hε1 : ε < 1) (hσ : 0 < σ1_sq) (hs2 : 0 < s2_mse) :
    let s_star : Rat := ((1 - ε) / ((1 - ε) * (1 - ε) + σ1_sq)) * s2_mse
    let obj : Rat → Rat := fun s =>
      distSq (fun i => s2_mse * y_sig i) (fun i => s * ((1 - ε) * y_sig i + y_noise i))
    (∀ s : Rat, obj s_star ≤ obj s) ∧
    (s2_mse < s_star ↔ σ1_sq < ε * (1 - ε)) ∧
    (let Y := matMul2 W2_r4 W1_r4
     let Z := matMul2 W2_r4 W1hat_r4
     let s_true := matFrobInner Y Z / matFrobSq Z
     let sig1_raw := matFrobSq E1_r4 / matFrobSq W1_r4
     let s_form := (4 / 5 : Rat) / ((4 / 5 : Rat) * (4 / 5 : Rat) + sig1_raw)
     sig1_raw = 1 / 16 ∧
     s_true = 80 / 689 ∧
     s_form = 320 / 281 ∧
     s_true < 1 ∧ 1 < s_form ∧
     (∀ s : Rat, matDistSq Y (fun i j => s_true * Z i j) ≤ matDistSq Y (fun i j => s * Z i j))) := by
  intro s_star obj
  have _ := hε0
  have h1me : 0 < 1 - ε := by grind
  have hden : 0 < (1 - ε) * (1 - ε) + σ1_sq := by
    have : 0 < (1 - ε) * (1 - ε) := Rat.mul_pos h1me h1me
    grind
  have hden_ne : (1 - ε) * (1 - ε) + σ1_sq ≠ 0 := by grind
  have hy_ne : normSq y_sig ≠ 0 := by grind
  have hyn : normSq y_noise = σ1_sq * normSq y_sig := (rat_div_eq_iff hy_ne).mp hratio
  have hobj_eq : ∀ s : Rat,
      obj s = (((1 - ε) * (1 - ε) + σ1_sq) * normSq y_sig) * (s * s) -
              2 * ((1 - ε) * s2_mse * normSq y_sig) * s +
              (s2_mse * s2_mse * normSq y_sig) := by
    intro s
    unfold obj distSq
    have hfun : (fun i => s2_mse * y_sig i - s * ((1 - ε) * y_sig i + y_noise i)) =
        (fun i => (s2_mse - s * (1 - ε)) * y_sig i - s * y_noise i) := by
      funext i; grind
    rw [hfun, normSq_sub, normSq_scale, normSq_scale, dot_scale_left, dot_scale_right, horth, hyn]
    grind
  refine ⟨?_, ?_, ?_⟩
  · intro s
    rw [hobj_eq s_star, hobj_eq s]
    have ha_pos : 0 < ((1 - ε) * (1 - ε) + σ1_sq) * normSq y_sig := Rat.mul_pos hden hy
    have ha_ne : ((1 - ε) * (1 - ε) + σ1_sq) * normSq y_sig ≠ 0 := by grind
    have hs_eq : s_star = ((1 - ε) * s2_mse * normSq y_sig) /
        (((1 - ε) * (1 - ε) + σ1_sq) * normSq y_sig) := by
      rw [rat_eq_div_iff ha_ne]
      have hc : ((1 - ε) / ((1 - ε) * (1 - ε) + σ1_sq)) * ((1 - ε) * (1 - ε) + σ1_sq) = 1 - ε := by
        rw [Rat.mul_comm]; exact rat_mul_div_cancel hden_ne
      change ((1 - ε) / ((1 - ε) * (1 - ε) + σ1_sq)) * s2_mse *
          (((1 - ε) * (1 - ε) + σ1_sq) * normSq y_sig) = _
      calc ((1 - ε) / ((1 - ε) * (1 - ε) + σ1_sq)) * s2_mse *
            (((1 - ε) * (1 - ε) + σ1_sq) * normSq y_sig)
          = (((1 - ε) / ((1 - ε) * (1 - ε) + σ1_sq)) * ((1 - ε) * (1 - ε) + σ1_sq)) *
            (s2_mse * normSq y_sig) := by grind
        _ = (1 - ε) * (s2_mse * normSq y_sig) := by rw [hc]
        _ = (1 - ε) * s2_mse * normSq y_sig := by grind
    rw [hs_eq, quad_vertex_attained _ _ _ ha_ne]
    exact quad_vertex_min _ _ _ s ha_pos
  · have hmul_iff : s2_mse < s_star ↔ 1 < (1 - ε) / ((1 - ε) * (1 - ε) + σ1_sq) := by
      change s2_mse < ((1 - ε) / ((1 - ε) * (1 - ε) + σ1_sq)) * s2_mse ↔ _
      constructor
      · intro h
        exact Classical.byContradiction fun hle => by
          have : 0 ≤ (1 - (1 - ε) / ((1 - ε) * (1 - ε) + σ1_sq)) * s2_mse :=
            Rat.mul_nonneg (by grind) (by grind)
          grind
      · intro h
        have : 0 < ((1 - ε) / ((1 - ε) * (1 - ε) + σ1_sq) - 1) * s2_mse :=
          Rat.mul_pos (by grind) hs2
        grind
    rw [hmul_iff, rat_lt_div_iff hden]
    grind
  · have hsig1 : matFrobSq E1_r4 / matFrobSq W1_r4 = 1 / 16 := by
      simp [matFrobSq, matFrobInner, E1_r4, W1_r4, sumFin, dot]; grind
    have hinner : matFrobInner (matMul2 W2_r4 W1_r4) (matMul2 W2_r4 W1hat_r4) = 4 / 5 := by
      simp [matFrobInner, matMul2, W2_r4, W1_r4, W1hat_r4, E1_r4, sumFin, dot]; grind
    have hsqZ : matFrobSq (matMul2 W2_r4 W1hat_r4) = 689 / 100 := by
      simp [matFrobSq, matFrobInner, matMul2, W2_r4, W1_r4, W1hat_r4, E1_r4, sumFin, dot]; grind
    have hstrue : matFrobInner (matMul2 W2_r4 W1_r4) (matMul2 W2_r4 W1hat_r4) /
        matFrobSq (matMul2 W2_r4 W1hat_r4) = 80 / 689 := by
      rw [hinner, hsqZ]; grind
    have hsform : (4 / 5 : Rat) / ((4 / 5 : Rat) * (4 / 5 : Rat) + matFrobSq E1_r4 / matFrobSq W1_r4) =
        320 / 281 := by
      rw [hsig1]; grind
    refine ⟨hsig1, hstrue, hsform, by rw [hstrue]; grind, by rw [hsform]; grind, ?_⟩
    intro s
    have hval : ∀ t : Rat,
        matDistSq (matMul2 W2_r4 W1_r4) (fun i j => t * matMul2 W2_r4 W1hat_r4 i j) =
          (689 / 100 : Rat) * (t * t) - 2 * (4 / 5 : Rat) * t + 1 := by
      intro t
      simp [matDistSq, matFrobSq, matFrobInner, matMul2, W2_r4, W1_r4, W1hat_r4, E1_r4,
        sumFin, dot]
      grind
    rw [hval, hval]
    have hst : matFrobInner (matMul2 W2_r4 W1_r4) (matMul2 W2_r4 W1hat_r4) /
        matFrobSq (matMul2 W2_r4 W1hat_r4) = (4 / 5 : Rat) / (689 / 100 : Rat) := by
      rw [hinner, hsqZ]
    rw [hst, quad_vertex_attained (689 / 100) (4 / 5) 1 (by grind)]
    exact quad_vertex_min (689 / 100) (4 / 5) 1 s (by grind)

/-! ### Group 3 (`U2.3(2),(3)`) Proofs -/

theorem thm_u2_3_wperp_contraction_and_r6_counterexample {E D : Nat}
    (hE : 0 < E) (W : Fin E → Fin D → Rat) (hW : 0 < matFrobSq W) :
    let wbar := colMean W
    let Wp := rowCenter W
    let η_cm := ((E : Rat) * normSq wbar) / matFrobSq W
    (∀ (x : Fin D → Rat) (e : Fin E), matVec W x e = matVec Wp x e + dot wbar x) ∧
    matFrobSq W = matFrobSq Wp + (E : Rat) * normSq wbar ∧
    (0 ≤ η_cm ∧ η_cm ≤ 1) ∧
    matFrobSq Wp = (1 - η_cm) * matFrobSq W ∧
    (∀ c : Rat, 0 < c → (c * matFrobSq Wp < c * matFrobSq W ↔ 0 < η_cm)) ∧
    (matDistSq W_r6 W_r6 = 0 ∧
      matDistSq (rowCenter W_r6) WperpRound_r6 = 1 / 3 ∧
      matDistSq (rowCenter W_r6) WperpRound_r6 / 6 = 1 / 18 ∧
      (∀ Z : Fin 3 → Fin 2 → Int,
        (1 / 3 : Rat) ≤ matDistSq (rowCenter W_r6) (fun e j => (Z e j : Rat)))) ∧
    (∀ (x : Fin D → Rat) (e : Fin E), dot wbar x ≠ 0 → matVec Wp x e ≠ matVec W x e) := by
  intro wbar Wp η_cm
  have hE_pos : (0 : Rat) < (E : Rat) := nat_lt_rat_lt hE
  have hE_ne : (E : Rat) ≠ 0 := by grind
  have hW_ne : matFrobSq W ≠ 0 := by grind
  have hshift : ∀ (x : Fin D → Rat) (e : Fin E), matVec W x e = matVec Wp x e + dot wbar x := by
    intro x e
    unfold matVec Wp rowCenter
    rw [dot_sub_left]
    grind
  have hpyth : matFrobSq W = matFrobSq Wp + (E : Rat) * normSq wbar := by
    unfold matFrobSq matFrobInner normSq dot
    rw [sumFin_swap (fun e j => W e j * W e j), sumFin_swap (fun e j => Wp e j * Wp e j)]
    rw [← sumFin_mul_left (E : Rat), ← sumFin_add]
    apply sumFin_congr
    intro j
    have hsum_w : sumFin (fun e => W e j) = (E : Rat) * wbar j := by
      unfold wbar colMean
      have : (E : Rat) * ((1 / (E : Rat)) * sumFin (fun e => W e j)) =
          ((E : Rat) * (1 / (E : Rat))) * sumFin (fun e => W e j) := by grind
      rw [this, rat_mul_div_cancel hE_ne]; grind
    have hrow : sumFin (fun e => Wp e j * Wp e j) =
        sumFin (fun e => W e j * W e j) - 2 * wbar j * sumFin (fun e => W e j) +
        sumFin (fun (_ : Fin E) => wbar j * wbar j) := by
      have h1 : sumFin (fun e => Wp e j * Wp e j) =
          sumFin (fun e => (W e j * W e j - (2 * wbar j) * W e j) + wbar j * wbar j) :=
        sumFin_congr (fun e => by unfold Wp rowCenter; grind)
      rw [h1, sumFin_add, sumFin_sub, sumFin_mul_left]
    rw [hrow, hsum_w, sumFin_const]
    grind
  have hWp_nn : 0 ≤ matFrobSq Wp :=
    sumFin_nonneg (fun e => normSq_nonneg (Wp e))
  have hcm_nn : 0 ≤ (E : Rat) * normSq wbar :=
    Rat.mul_nonneg (by grind) (normSq_nonneg wbar)
  have hη_nn : 0 ≤ η_cm := rat_div_nonneg hcm_nn hW
  have hη_le1 : η_cm ≤ 1 := by
    rw [rat_div_le_iff hW]
    grind
  have hcontr : matFrobSq Wp = (1 - η_cm) * matFrobSq W := by
    have hcan : η_cm * matFrobSq W = (E : Rat) * normSq wbar := by
      rw [Rat.mul_comm]; exact rat_mul_div_cancel hW_ne
    grind
  refine ⟨hshift, hpyth, ⟨hη_nn, hη_le1⟩, hcontr, ?_, ?_, ?_⟩
  · intro c hc
    rw [hcontr]
    constructor
    · intro h
      exact Classical.byContradiction fun hle => by
        have hη0 : η_cm = 0 := by grind
        rw [hη0] at h; grind
    · intro hηpos
      have : 0 < c * (η_cm * matFrobSq W) := Rat.mul_pos hc (Rat.mul_pos hηpos hW)
      grind
  · have hr6_0 : matDistSq W_r6 W_r6 = 0 := by
      simp [matDistSq, matFrobSq, matFrobInner, W_r6, sumFin, dot]; grind
    have hr6_1 : matDistSq (rowCenter W_r6) WperpRound_r6 = 1 / 3 := by
      simp [matDistSq, matFrobSq, matFrobInner, rowCenter, colMean, W_r6, WperpRound_r6, sumFin, dot]
      grind
    have hr6_lb : ∀ Z : Fin 3 → Fin 2 → Int,
        (1 / 3 : Rat) ≤ matDistSq (rowCenter W_r6) (fun e j => (Z e j : Rat)) := by
      intro Z
      have hthird : ∀ k : Int,
          (1 / 9 : Rat) ≤ ((1 / 3 : Rat) - (k : Rat)) * ((1 / 3 : Rat) - (k : Rat)) := by
        intro k
        by_cases hk : k ≤ 0
        · have hk_r : (k : Rat) ≤ (0 : Rat) := Rat.intCast_le_intCast.mpr hk
          have hmul : 0 ≤ (((1 / 3 : Rat) - (k : Rat)) - 1 / 3) *
              (((1 / 3 : Rat) - (k : Rat)) + 1 / 3) :=
            Rat.mul_nonneg (by grind) (by grind)
          grind
        · have hk1 : (1 : Int) ≤ k := by omega
          have hk_r : (1 : Rat) ≤ (k : Rat) := Rat.intCast_le_intCast.mpr hk1
          have hmul : 0 ≤ (((k : Rat) - 1 / 3) - 1 / 3) * (((k : Rat) - 1 / 3) + 1 / 3) :=
            Rat.mul_nonneg (by grind) (by grind)
          grind
      have hneg23 : ∀ k : Int,
          (1 / 9 : Rat) ≤ ((-(2 / 3 : Rat)) - (k : Rat)) * ((-(2 / 3 : Rat)) - (k : Rat)) := by
        intro k
        have heq : (-(2 / 3 : Rat)) - (k : Rat) = (1 / 3 : Rat) - ((k + 1 : Int) : Rat) := by
          rw [Rat.intCast_add]; grind
        rw [heq]
        exact hthird (k + 1)
      have h00 := hthird (Z 0 0)
      have h10 := hthird (Z 1 0)
      have h20 := hneg23 (Z 2 0)
      have h01 := sq_nonneg (-(Z 0 1 : Rat))
      have h11 := sq_nonneg (-(Z 1 1 : Rat))
      have h21 := sq_nonneg (-(Z 2 1 : Rat))
      have hrc00 : rowCenter W_r6 0 0 = 1 / 3 := by simp [rowCenter, colMean, W_r6, sumFin]; grind
      have hrc01 : rowCenter W_r6 0 1 = 0 := by simp [rowCenter, colMean, W_r6, sumFin]; grind
      have hrc10 : rowCenter W_r6 1 0 = 1 / 3 := by simp [rowCenter, colMean, W_r6, sumFin]; grind
      have hrc11 : rowCenter W_r6 1 1 = 0 := by simp [rowCenter, colMean, W_r6, sumFin]; grind
      have hrc20 : rowCenter W_r6 2 0 = -(2 / 3) := by simp [rowCenter, colMean, W_r6, sumFin]; grind
      have hrc21 : rowCenter W_r6 2 1 = 0 := by simp [rowCenter, colMean, W_r6, sumFin]; grind
      have hval : matDistSq (rowCenter W_r6) (fun e j => (Z e j : Rat)) =
          ((1 / 3 : Rat) - (Z 0 0 : Rat)) * ((1 / 3 : Rat) - (Z 0 0 : Rat)) +
          (-(Z 0 1 : Rat)) * (-(Z 0 1 : Rat)) +
          ((1 / 3 : Rat) - (Z 1 0 : Rat)) * ((1 / 3 : Rat) - (Z 1 0 : Rat)) +
          (-(Z 1 1 : Rat)) * (-(Z 1 1 : Rat)) +
          ((-(2 / 3 : Rat)) - (Z 2 0 : Rat)) * ((-(2 / 3 : Rat)) - (Z 2 0 : Rat)) +
          (-(Z 2 1 : Rat)) * (-(Z 2 1 : Rat)) := by
        change ((rowCenter W_r6 0 0 - (Z 0 0 : Rat)) * (rowCenter W_r6 0 0 - (Z 0 0 : Rat)) +
          ((rowCenter W_r6 0 1 - (Z 0 1 : Rat)) * (rowCenter W_r6 0 1 - (Z 0 1 : Rat)) + 0)) +
          (((rowCenter W_r6 1 0 - (Z 1 0 : Rat)) * (rowCenter W_r6 1 0 - (Z 1 0 : Rat)) +
          ((rowCenter W_r6 1 1 - (Z 1 1 : Rat)) * (rowCenter W_r6 1 1 - (Z 1 1 : Rat)) + 0)) +
          (((rowCenter W_r6 2 0 - (Z 2 0 : Rat)) * (rowCenter W_r6 2 0 - (Z 2 0 : Rat)) +
          ((rowCenter W_r6 2 1 - (Z 2 1 : Rat)) * (rowCenter W_r6 2 1 - (Z 2 1 : Rat)) + 0)) + 0)) = _
        rw [hrc00, hrc01, hrc10, hrc11, hrc20, hrc21]
        grind
      rw [hval]; grind
    refine ⟨hr6_0, hr6_1, by rw [hr6_1]; grind, hr6_lb⟩
  · intro x e hne heq
    have := hshift x e
    grind

theorem thm_u2_3_router_alignment_inversion
    (K σ_exp_sq η_tie_sq P_flip ΔP_flip z_exp z_delta : Rat)
    (hK : 0 < K) (hσ : 0 < σ_exp_sq) (hze : 0 < z_exp) :
    (moeOutputMSE K σ_exp_sq (z_exp * z_delta) (P_flip - ΔP_flip) η_tie_sq >
        moeOutputMSE K σ_exp_sq z_exp P_flip η_tie_sq ↔
      z_exp * (z_delta - 1) > (ΔP_flip * η_tie_sq) / (K * σ_exp_sq)) ∧
    (moeOutputMSE K σ_exp_sq (z_exp * z_delta) (P_flip - ΔP_flip) η_tie_sq >
        moeOutputMSE K σ_exp_sq z_exp P_flip η_tie_sq ↔
      z_delta - 1 > (ΔP_flip * η_tie_sq) / (K * σ_exp_sq * z_exp)) := by
  have hKσ : 0 < K * σ_exp_sq := Rat.mul_pos hK hσ
  have hKσz : 0 < K * σ_exp_sq * z_exp := Rat.mul_pos hKσ hze
  constructor
  · unfold moeOutputMSE
    change _ < _ ↔ (ΔP_flip * η_tie_sq) / (K * σ_exp_sq) < z_exp * (z_delta - 1)
    rw [rat_div_lt_iff hKσ]
    grind
  · unfold moeOutputMSE
    change _ < _ ↔ (ΔP_flip * η_tie_sq) / (K * σ_exp_sq * z_exp) < z_delta - 1
    rw [rat_div_lt_iff hKσz]
    grind

/-! ### Group 4 (`U3.1`) Proofs -/

theorem thm_u3_1_delta_rad_and_anisotropic_compression {D m : Nat}
    (c_hat q r r_hat : Fin D → Rat) (hc : normSq c_hat = 1)
    (p : Fin m → Rat) (hp : IsProbDist p)
    (δ_rad_s : Fin m → Rat) (e_perp_s : Fin m → Fin D → Rat)
    (hcross : expect p (fun i => δ_rad_s i * dot (fun j => q j - dot q c_hat * c_hat j) (e_perp_s i)) = 0)
    (trSigma lamMax : Rat) (htr : 0 < trSigma) (hlamMax : 0 < lamMax) :
    let e : Fin D → Rat := fun j => r j - r_hat j
    let δ_rad : Rat := dot c_hat e
    let e_perp : Fin D → Rat := fun j => e j - δ_rad * c_hat j
    let c_q : Rat := dot q c_hat
    let q_perp : Fin D → Rat := fun j => q j - c_q * c_hat j
    let σ_rad_sq : Rat := expect p (fun i => δ_rad_s i * δ_rad_s i)
    let v_perp : Rat := expect p (fun i => dot q_perp (e_perp_s i) * dot q_perp (e_perp_s i))
    let mse_raw : Rat := expect p (fun i =>
      (c_q * δ_rad_s i + dot q_perp (e_perp_s i)) * (c_q * δ_rad_s i + dot q_perp (e_perp_s i)))
    let mse_comp : Rat := v_perp
    dot c_hat e_perp = 0 ∧
    dot c_hat q_perp = 0 ∧
    dot q r - (dot q r_hat + c_q * δ_rad) = dot q_perp e_perp ∧
    mse_raw = c_q * c_q * σ_rad_sq + v_perp ∧
    (0 < normSq q_perp → 0 < v_perp → v_perp ≤ lamMax * normSq q_perp →
      let κ_perp := trSigma * normSq q_perp / v_perp
      let r_eff := trSigma / lamMax
      r_eff ≤ κ_perp ∧
      mse_comp / mse_raw =
        1 / (1 + κ_perp * (c_q * c_q / normSq q_perp) * (σ_rad_sq / trSigma)) ∧
      (c_q * c_q + normSq q_perp = 1 → κ_perp * (σ_rad_sq / trSigma) = 1 →
        mse_comp / mse_raw = 1 - c_q * c_q)) := by
  intro e δ_rad e_perp c_q q_perp σ_rad_sq v_perp mse_raw mse_comp
  have hc_dot : dot c_hat c_hat = 1 := hc
  have he_orth : dot c_hat e_perp = 0 := by
    unfold e_perp
    rw [dot_sub_right, dot_scale_right, hc_dot]; grind
  have hq_orth : dot c_hat q_perp = 0 := by
    unfold q_perp
    rw [dot_sub_right, dot_scale_right, hc_dot, dot_comm c_hat q]; grind
  have hcancel : dot q r - (dot q r_hat + c_q * δ_rad) = dot q_perp e_perp := by
    have h1 : dot q r - dot q r_hat = dot q e := by rw [← dot_sub_right]
    have h2 : dot q_perp e_perp = dot q e_perp := by
      unfold q_perp
      rw [dot_sub_left, dot_scale_left, he_orth]; grind
    rw [h2]
    unfold e_perp
    rw [dot_sub_right, dot_scale_right, ← h1]
    grind
  have hraw : mse_raw = c_q * c_q * σ_rad_sq + v_perp := by
    unfold mse_raw σ_rad_sq v_perp
    have h1 : expect p (fun i =>
        (c_q * δ_rad_s i + dot q_perp (e_perp_s i)) * (c_q * δ_rad_s i + dot q_perp (e_perp_s i))) =
        expect p (fun i =>
          ((c_q * c_q) * (δ_rad_s i * δ_rad_s i) +
            (2 * c_q) * (δ_rad_s i * dot q_perp (e_perp_s i))) +
          dot q_perp (e_perp_s i) * dot q_perp (e_perp_s i)) := by
      unfold expect; exact sumFin_congr (fun i => by grind)
    rw [h1, expect_add, expect_add, expect_scale, expect_scale, hcross]
    grind
  refine ⟨he_orth, hq_orth, hcancel, hraw, ?_⟩
  intro hqp_pos hvp_pos hle_lam κ_perp r_eff
  have hσ_nn : 0 ≤ σ_rad_sq := expect_nonneg hp (fun i => sq_nonneg (δ_rad_s i))
  have hraw_pos : 0 < mse_raw := by
    rw [hraw]
    have : 0 ≤ c_q * c_q * σ_rad_sq := Rat.mul_nonneg (sq_nonneg c_q) hσ_nn
    grind
  have hreff : r_eff ≤ κ_perp := by
    unfold r_eff κ_perp
    rw [rat_le_div_iff hvp_pos]
    have hcan : (trSigma / lamMax) * v_perp = (trSigma * v_perp) / lamMax := by
      rw [Rat.div_def, Rat.div_def]; grind
    rw [hcan, rat_div_le_iff hlamMax]
    have hmul : 0 ≤ trSigma * (lamMax * normSq q_perp - v_perp) :=
      Rat.mul_nonneg (by grind) (by grind)
    grind
  have hratio_eq : mse_comp / mse_raw =
      1 / (1 + κ_perp * (c_q * c_q / normSq q_perp) * (σ_rad_sq / trSigma)) := by
    have hterm : κ_perp * (c_q * c_q / normSq q_perp) * (σ_rad_sq / trSigma) =
        (c_q * c_q * σ_rad_sq) / v_perp := by
      unfold κ_perp
      rw [rat_eq_div_iff (by grind)]
      have hcan1 : (trSigma * normSq q_perp / v_perp) * v_perp = trSigma * normSq q_perp := by
        rw [Rat.mul_comm]; exact rat_mul_div_cancel (by grind)
      have hcan2 : normSq q_perp * (c_q * c_q / normSq q_perp) = c_q * c_q :=
        rat_mul_div_cancel (by grind)
      have hcan3 : trSigma * (σ_rad_sq / trSigma) = σ_rad_sq :=
        rat_mul_div_cancel (by grind)
      calc (trSigma * normSq q_perp / v_perp) * (c_q * c_q / normSq q_perp) * (σ_rad_sq / trSigma) * v_perp
          = ((trSigma * normSq q_perp / v_perp) * v_perp) *
              (c_q * c_q / normSq q_perp) * (σ_rad_sq / trSigma) := by grind
        _ = (trSigma * normSq q_perp) * (c_q * c_q / normSq q_perp) * (σ_rad_sq / trSigma) := by rw [hcan1]
        _ = (trSigma * (σ_rad_sq / trSigma)) * (normSq q_perp * (c_q * c_q / normSq q_perp)) := by grind
        _ = σ_rad_sq * (c_q * c_q) := by rw [hcan3, hcan2]
        _ = c_q * c_q * σ_rad_sq := by grind
    rw [hterm]
    have hden_pos : 0 < 1 + c_q * c_q * σ_rad_sq / v_perp := by
      have : 0 ≤ c_q * c_q * σ_rad_sq / v_perp :=
        rat_div_nonneg (Rat.mul_nonneg (sq_nonneg c_q) hσ_nn) hvp_pos
      grind
    rw [rat_eq_div_iff (by grind)]
    have hcan : (v_perp / mse_raw) * (1 + c_q * c_q * σ_rad_sq / v_perp) =
        (v_perp + c_q * c_q * σ_rad_sq) / mse_raw := by
      rw [rat_eq_div_iff (by grind)]
      have h1 : (v_perp / mse_raw) * mse_raw = v_perp := by
        rw [Rat.mul_comm]; exact rat_mul_div_cancel (by grind)
      have h2 : v_perp * (c_q * c_q * σ_rad_sq / v_perp) = c_q * c_q * σ_rad_sq :=
        rat_mul_div_cancel (by grind)
      calc (v_perp / mse_raw) * (1 + c_q * c_q * σ_rad_sq / v_perp) * mse_raw
          = ((v_perp / mse_raw) * mse_raw) * (1 + c_q * c_q * σ_rad_sq / v_perp) := by grind
        _ = v_perp * (1 + c_q * c_q * σ_rad_sq / v_perp) := by rw [h1]
        _ = v_perp + v_perp * (c_q * c_q * σ_rad_sq / v_perp) := by grind
        _ = v_perp + c_q * c_q * σ_rad_sq := by rw [h2]
    change (v_perp / mse_raw) * (1 + c_q * c_q * σ_rad_sq / v_perp) = 1
    rw [hcan, hraw]
    rw [rat_div_eq_iff (by grind)]; grind
  refine ⟨hreff, hratio_eq, ?_⟩
  intro hunit hiso
  rw [hratio_eq]
  have h1 : κ_perp * (c_q * c_q / normSq q_perp) * (σ_rad_sq / trSigma) =
      c_q * c_q / normSq q_perp := by
    calc κ_perp * (c_q * c_q / normSq q_perp) * (σ_rad_sq / trSigma)
        = (κ_perp * (σ_rad_sq / trSigma)) * (c_q * c_q / normSq q_perp) := by grind
      _ = 1 * (c_q * c_q / normSq q_perp) := by rw [hiso]
      _ = c_q * c_q / normSq q_perp := by grind
  rw [h1]
  have hqp_eq : normSq q_perp = 1 - c_q * c_q := by grind
  rw [hqp_eq] at hqp_pos ⊢
  have hden2 : 1 + c_q * c_q / (1 - c_q * c_q) = 1 / (1 - c_q * c_q) := by
    rw [rat_eq_div_iff (by grind)]
    have hcan : (c_q * c_q / (1 - c_q * c_q)) * (1 - c_q * c_q) = c_q * c_q := by
      rw [Rat.mul_comm]; exact rat_mul_div_cancel (by grind)
    grind
  rw [hden2]
  rw [rat_div_eq_iff (by
    have : 0 < 1 / (1 - c_q * c_q) := rat_div_pos (by grind) hqp_pos
    grind)]
  rw [rat_mul_div_cancel (by grind)]

theorem thm_u3_1_soar_spilling_monotonicity
    (a0 aLam b0 bLam lam : Rat)
    (hlam : 0 < lam) (ha0 : 0 < a0) (haLam : 0 < aLam)
    (hmin0 : a0 ≤ aLam) (hminLam : aLam + lam * bLam ≤ a0 + lam * b0) (hb0 : 0 ≤ b0) :
    bLam ≤ b0 ∧
    bLam / aLam ≤ b0 / a0 ∧
    (a0 < aLam → bLam < b0) := by
  have hb_le : bLam ≤ b0 := Classical.byContradiction fun hgt => by
    have : 0 < lam * (bLam - b0) := Rat.mul_pos hlam (by grind)
    grind
  have hdiv : bLam / aLam ≤ b0 / a0 := by
    rw [rat_div_le_iff haLam]
    have h1 : bLam ≤ b0 := hb_le
    have h2 : b0 ≤ (b0 / a0) * aLam := by
      have : 0 ≤ (b0 / a0) * (aLam - a0) :=
        Rat.mul_nonneg (rat_div_nonneg hb0 ha0) (by grind)
      have hcan : (b0 / a0) * a0 = b0 := by
        rw [Rat.mul_comm]; exact rat_mul_div_cancel (by grind)
      grind
    grind
  refine ⟨hb_le, hdiv, ?_⟩
  intro hlt
  exact Classical.byContradiction fun hge => by
    have : 0 ≤ lam * (bLam - b0) := Rat.mul_nonneg (by grind) (by grind)
    grind

theorem thm_u3_1_rabitq_crossover {D : Nat}
    (d_c d_hat : Fin D → Rat)
    (hdhat : normSq d_hat = 1) (hdc : 0 < normSq d_c) (hdot : 0 < dot d_c d_hat)
    (cphi cth2 κ_perp : Rat)
    (hcphi0 : 0 < cphi) (hcphi1 : cphi < 1)
    (hcth0 : 0 < cth2) (hcth1 : cth2 < 1) (hκ : 0 < κ_perp) :
    let s_unb := normSq d_c / dot d_c d_hat
    let cphi2 := (dot d_c d_hat * dot d_c d_hat) / normSq d_c
    let cot2 := cth2 / (1 - cth2)
    dot d_c (fun j => s_unb * d_hat j - d_c j) = 0 ∧
    distSq (fun j => s_unb * d_hat j) d_c = normSq d_c * (1 - cphi2) / cphi2 ∧
    (cphi2 < 1 →
      normSq d_c * (1 - cphi2) < distSq (fun j => s_unb * d_hat j) d_c) ∧
    (rabitqIPMSE cphi cth2 κ_perp (1 / cphi) < rabitqIPMSE cphi cth2 κ_perp 1 ↔
      ((1 + cphi) / cphi) * ((1 + cphi) / cphi) < κ_perp * cot2) ∧
    (rabitqIPMSE cphi cth2 κ_perp (1 / cphi) < rabitqIPMSE cphi cth2 κ_perp cphi ↔
      (1 + cphi * cphi) / (cphi * cphi) < κ_perp * cot2) := by
  intro s_unb cphi2 cot2
  have _ := hcth0
  have hdot_ne : dot d_c d_hat ≠ 0 := by grind
  have hdc_ne : normSq d_c ≠ 0 := by grind
  have hcphi2_pos : 0 < cphi2 := rat_div_pos (Rat.mul_pos hdot hdot) hdc
  have hcphi2_ne : cphi2 ≠ 0 := by grind
  have horth : dot d_c (fun j => s_unb * d_hat j - d_c j) = 0 := by
    rw [dot_sub_right, dot_scale_right]
    have hcan : s_unb * dot d_c d_hat = normSq d_c := by
      rw [Rat.mul_comm]; exact rat_mul_div_cancel hdot_ne
    change s_unb * dot d_c d_hat - normSq d_c = 0
    rw [hcan]; grind
  have hdist : distSq (fun j => s_unb * d_hat j) d_c = normSq d_c * (1 - cphi2) / cphi2 := by
    unfold distSq
    rw [normSq_sub, normSq_scale, hdhat, dot_scale_left, dot_comm d_hat d_c]
    have hcan1 : s_unb * dot d_c d_hat = normSq d_c := by
      rw [Rat.mul_comm]; exact rat_mul_div_cancel hdot_ne
    rw [hcan1]
    rw [rat_eq_div_iff hcphi2_ne]
    have hcan2 : s_unb * s_unb * cphi2 = normSq d_c := by
      unfold s_unb cphi2
      have h1 : (normSq d_c / dot d_c d_hat) * dot d_c d_hat = normSq d_c := by
        rw [Rat.mul_comm]; exact rat_mul_div_cancel hdot_ne
      have h2 : (normSq d_c / dot d_c d_hat) * (normSq d_c / dot d_c d_hat) *
          (dot d_c d_hat * dot d_c d_hat) = normSq d_c * normSq d_c := by
        calc _ = ((normSq d_c / dot d_c d_hat) * dot d_c d_hat) *
                 ((normSq d_c / dot d_c d_hat) * dot d_c d_hat) := by grind
          _ = normSq d_c * normSq d_c := by rw [h1]
      apply rat_eq_of_mul_eq_right hdc_ne
      have h3 : ((dot d_c d_hat * dot d_c d_hat) / normSq d_c) * normSq d_c =
          dot d_c d_hat * dot d_c d_hat := by
        rw [Rat.mul_comm]; exact rat_mul_div_cancel hdc_ne
      calc _ = ((normSq d_c / dot d_c d_hat) * (normSq d_c / dot d_c d_hat)) *
               (((dot d_c d_hat * dot d_c d_hat) / normSq d_c) * normSq d_c) := by grind
        _ = ((normSq d_c / dot d_c d_hat) * (normSq d_c / dot d_c d_hat)) *
               (dot d_c d_hat * dot d_c d_hat) := by rw [h3]
        _ = normSq d_c * normSq d_c := h2
    grind
  refine ⟨horth, hdist, ?_, ?_, ?_⟩
  · intro hlt1
    rw [hdist, rat_lt_div_iff hcphi2_pos]
    have hpos : 0 < normSq d_c * (1 - cphi2) := Rat.mul_pos hdc (by grind)
    have hmul : 0 < normSq d_c * (1 - cphi2) * (1 - cphi2) := Rat.mul_pos hpos (by grind)
    grind
  · -- vs norm-matched (γ = 1)
    have h1mc : 0 < 1 - cphi := by grind
    have h1mt : 0 < 1 - cth2 := by grind
    have hc2 : 0 < cphi * cphi := Rat.mul_pos hcphi0 hcphi0
    have hcan_c : (1 / cphi) * cphi = 1 := by rw [Rat.mul_comm]; exact rat_mul_div_cancel (by grind)
    unfold rabitqIPMSE
    rw [hcan_c]
    have hdiff_eq :
        (cth2 * (1 * cphi - 1) * (1 * cphi - 1) + (1 - cth2) * (1 * 1) * (1 - cphi * cphi) / κ_perp) -
        (cth2 * (1 - 1) * (1 - 1) + (1 - cth2) * ((1 / cphi) * (1 / cphi)) * (1 - cphi * cphi) / κ_perp) =
        ((1 - cphi) * (1 - cphi) * (1 - cth2) / κ_perp) *
          (κ_perp * cot2 - ((1 + cphi) / cphi) * ((1 + cphi) / cphi)) := by
      have hκ_ne : κ_perp ≠ 0 := by grind
      have h1mt_ne : 1 - cth2 ≠ 0 := by grind
      have hc_ne : cphi ≠ 0 := by grind
      have hcot : (1 - cth2) * cot2 = cth2 := rat_mul_div_cancel h1mt_ne
      -- Clear denominator κ_perp * (cphi * cphi)
      have hden_ne : κ_perp * (cphi * cphi) ≠ 0 := by
        have := Rat.mul_pos hκ hc2; grind
      apply rat_eq_of_mul_eq_right hden_ne
      have hk1 : ∀ x : Rat, (x / κ_perp) * κ_perp = x := fun x => by
        rw [Rat.mul_comm]; exact rat_mul_div_cancel hκ_ne
      have hc_mul1 : ((1 / cphi) * (1 / cphi)) * (cphi * cphi) = 1 := by
        calc _ = ((1 / cphi) * cphi) * ((1 / cphi) * cphi) := by grind
          _ = 1 := by rw [hcan_c]; grind
      have hc_mul2 : (((1 + cphi) / cphi) * ((1 + cphi) / cphi)) * (cphi * cphi) =
          (1 + cphi) * (1 + cphi) := by
        have hcp : ((1 + cphi) / cphi) * cphi = 1 + cphi := by
          rw [Rat.mul_comm]; exact rat_mul_div_cancel hc_ne
        calc _ = (((1 + cphi) / cphi) * cphi) * (((1 + cphi) / cphi) * cphi) := by grind
          _ = (1 + cphi) * (1 + cphi) := by rw [hcp]
      have hL1 : ((1 - cth2) * (1 * 1) * (1 - cphi * cphi) / κ_perp) * (κ_perp * (cphi * cphi)) =
          (1 - cth2) * (1 - cphi * cphi) * (cphi * cphi) := by
        calc _ = (((1 - cth2) * (1 * 1) * (1 - cphi * cphi) / κ_perp) * κ_perp) * (cphi * cphi) := by grind
          _ = (1 - cth2) * (1 * 1) * (1 - cphi * cphi) * (cphi * cphi) := by rw [hk1]
          _ = (1 - cth2) * (1 - cphi * cphi) * (cphi * cphi) := by grind
      have hL2 : ((1 - cth2) * ((1 / cphi) * (1 / cphi)) * (1 - cphi * cphi) / κ_perp) *
          (κ_perp * (cphi * cphi)) = (1 - cth2) * (1 - cphi * cphi) := by
        calc _ = (((1 - cth2) * ((1 / cphi) * (1 / cphi)) * (1 - cphi * cphi) / κ_perp) * κ_perp) *
                 (cphi * cphi) := by grind
          _ = (1 - cth2) * (1 - cphi * cphi) * (((1 / cphi) * (1 / cphi)) * (cphi * cphi)) := by
                rw [hk1]; grind
          _ = (1 - cth2) * (1 - cphi * cphi) := by rw [hc_mul1]; grind
      have hR : (((1 - cphi) * (1 - cphi) * (1 - cth2) / κ_perp) *
            (κ_perp * cot2 - ((1 + cphi) / cphi) * ((1 + cphi) / cphi))) *
            (κ_perp * (cphi * cphi)) =
          (1 - cphi) * (1 - cphi) * (cth2 * κ_perp * (cphi * cphi) -
            (1 - cth2) * ((1 + cphi) * (1 + cphi))) := by
        calc _ = ((((1 - cphi) * (1 - cphi) * (1 - cth2) / κ_perp) * κ_perp)) *
                 ((κ_perp * cot2 - ((1 + cphi) / cphi) * ((1 + cphi) / cphi)) * (cphi * cphi)) := by grind
          _ = ((1 - cphi) * (1 - cphi) * (1 - cth2)) *
                 (κ_perp * cot2 * (cphi * cphi) -
                  (((1 + cphi) / cphi) * ((1 + cphi) / cphi)) * (cphi * cphi)) := by rw [hk1]; grind
          _ = ((1 - cphi) * (1 - cphi)) *
                 (((1 - cth2) * cot2) * κ_perp * (cphi * cphi) -
                  (1 - cth2) * ((1 + cphi) * (1 + cphi))) := by rw [hc_mul2]; grind
          _ = (1 - cphi) * (1 - cphi) * (cth2 * κ_perp * (cphi * cphi) -
                (1 - cth2) * ((1 + cphi) * (1 + cphi))) := by rw [hcot]
      rw [hR]
      have hL : ((cth2 * (1 * cphi - 1) * (1 * cphi - 1) + (1 - cth2) * (1 * 1) * (1 - cphi * cphi) / κ_perp) -
           (cth2 * (1 - 1) * (1 - 1) + (1 - cth2) * ((1 / cphi) * (1 / cphi)) * (1 - cphi * cphi) / κ_perp)) *
            (κ_perp * (cphi * cphi)) =
          cth2 * (1 - cphi) * (1 - cphi) * κ_perp * (cphi * cphi) +
            (1 - cth2) * (1 - cphi * cphi) * (cphi * cphi) -
            (1 - cth2) * (1 - cphi * cphi) := by
        have hdist_mul : ∀ a b c d : Rat, ((a + b) - (0 + c)) * d = a * d + b * d - c * d := by
          intro a b c d; grind
        have hz0 : cth2 * (1 - 1) * (1 - 1) = 0 := by grind
        rw [hz0, hdist_mul, hL1, hL2]; grind
      rw [hL]; grind
    have hfac_pos : 0 < (1 - cphi) * (1 - cphi) * (1 - cth2) / κ_perp :=
      rat_div_pos (Rat.mul_pos (Rat.mul_pos h1mc h1mc) h1mt) hκ
    constructor
    · intro h
      exact Classical.byContradiction fun hle => by
        have : 0 ≤ ((1 - cphi) * (1 - cphi) * (1 - cth2) / κ_perp) *
            (((1 + cphi) / cphi) * ((1 + cphi) / cphi) - κ_perp * cot2) :=
          Rat.mul_nonneg (by grind) (by grind)
        grind
    · intro h
      have : 0 < ((1 - cphi) * (1 - cphi) * (1 - cth2) / κ_perp) *
          (κ_perp * cot2 - ((1 + cphi) / cphi) * ((1 + cphi) / cphi)) :=
        Rat.mul_pos hfac_pos (by grind)
      grind
  · -- vs MMSE (γ = cphi)
    have h1mc2 : 0 < 1 - cphi * cphi := by
      have : 0 < (1 - cphi) * (1 + cphi) := Rat.mul_pos (by grind) (by grind)
      grind
    have h1mt : 0 < 1 - cth2 := by grind
    have hc2 : 0 < cphi * cphi := Rat.mul_pos hcphi0 hcphi0
    have hcan_c : (1 / cphi) * cphi = 1 := by rw [Rat.mul_comm]; exact rat_mul_div_cancel (by grind)
    unfold rabitqIPMSE
    rw [hcan_c]
    have hdiff_eq :
        (cth2 * (cphi * cphi - 1) * (cphi * cphi - 1) +
          (1 - cth2) * (cphi * cphi) * (1 - cphi * cphi) / κ_perp) -
        (cth2 * (1 - 1) * (1 - 1) +
          (1 - cth2) * ((1 / cphi) * (1 / cphi)) * (1 - cphi * cphi) / κ_perp) =
        ((1 - cphi * cphi) * (1 - cphi * cphi) * (1 - cth2) / κ_perp) *
          (κ_perp * cot2 - (1 + cphi * cphi) / (cphi * cphi)) := by
      have hκ_ne : κ_perp ≠ 0 := by grind
      have h1mt_ne : 1 - cth2 ≠ 0 := by grind
      have hc2_ne : cphi * cphi ≠ 0 := by grind
      have hcot : (1 - cth2) * cot2 = cth2 := rat_mul_div_cancel h1mt_ne
      have hden_ne : κ_perp * (cphi * cphi) ≠ 0 := by
        have := Rat.mul_pos hκ hc2; grind
      apply rat_eq_of_mul_eq_right hden_ne
      have hk1 : ∀ x : Rat, (x / κ_perp) * κ_perp = x := fun x => by
        rw [Rat.mul_comm]; exact rat_mul_div_cancel hκ_ne
      have hc_mul1 : ((1 / cphi) * (1 / cphi)) * (cphi * cphi) = 1 := by
        calc _ = ((1 / cphi) * cphi) * ((1 / cphi) * cphi) := by grind
          _ = 1 := by rw [hcan_c]; grind
      have hc_mul2 : ((1 + cphi * cphi) / (cphi * cphi)) * (cphi * cphi) = 1 + cphi * cphi := by
        rw [Rat.mul_comm]; exact rat_mul_div_cancel hc2_ne
      have hL1 : ((1 - cth2) * (cphi * cphi) * (1 - cphi * cphi) / κ_perp) *
          (κ_perp * (cphi * cphi)) = (1 - cth2) * (1 - cphi * cphi) * (cphi * cphi) * (cphi * cphi) := by
        calc _ = (((1 - cth2) * (cphi * cphi) * (1 - cphi * cphi) / κ_perp) * κ_perp) *
                 (cphi * cphi) := by grind
          _ = (1 - cth2) * (1 - cphi * cphi) * (cphi * cphi) * (cphi * cphi) := by rw [hk1]; grind
      have hL2 : ((1 - cth2) * ((1 / cphi) * (1 / cphi)) * (1 - cphi * cphi) / κ_perp) *
          (κ_perp * (cphi * cphi)) = (1 - cth2) * (1 - cphi * cphi) := by
        calc _ = (((1 - cth2) * ((1 / cphi) * (1 / cphi)) * (1 - cphi * cphi) / κ_perp) * κ_perp) *
                 (cphi * cphi) := by grind
          _ = (1 - cth2) * (1 - cphi * cphi) * (((1 / cphi) * (1 / cphi)) * (cphi * cphi)) := by
                rw [hk1]; grind
          _ = (1 - cth2) * (1 - cphi * cphi) := by rw [hc_mul1]; grind
      have hR : (((1 - cphi * cphi) * (1 - cphi * cphi) * (1 - cth2) / κ_perp) *
            (κ_perp * cot2 - (1 + cphi * cphi) / (cphi * cphi))) *
            (κ_perp * (cphi * cphi)) =
          (1 - cphi * cphi) * (1 - cphi * cphi) * (cth2 * κ_perp * (cphi * cphi) -
            (1 - cth2) * (1 + cphi * cphi)) := by
        calc _ = (((1 - cphi * cphi) * (1 - cphi * cphi) * (1 - cth2) / κ_perp) * κ_perp) *
                 ((κ_perp * cot2 - (1 + cphi * cphi) / (cphi * cphi)) * (cphi * cphi)) := by grind
          _ = ((1 - cphi * cphi) * (1 - cphi * cphi) * (1 - cth2)) *
                 (κ_perp * cot2 * (cphi * cphi) -
                  ((1 + cphi * cphi) / (cphi * cphi)) * (cphi * cphi)) := by rw [hk1]; grind
          _ = ((1 - cphi * cphi) * (1 - cphi * cphi)) *
                 (((1 - cth2) * cot2) * κ_perp * (cphi * cphi) -
                  (1 - cth2) * (1 + cphi * cphi)) := by rw [hc_mul2]; grind
          _ = (1 - cphi * cphi) * (1 - cphi * cphi) * (cth2 * κ_perp * (cphi * cphi) -
                (1 - cth2) * (1 + cphi * cphi)) := by rw [hcot]
      rw [hR]
      have hz0 : cth2 * (1 - 1) * (1 - 1) = 0 := by grind
      have hdist_mul : ∀ a b c d : Rat, ((a + b) - (0 + c)) * d = a * d + b * d - c * d := by
        intro a b c d; grind
      rw [hz0, hdist_mul, hL1, hL2]; grind
    have hfac_pos : 0 < (1 - cphi * cphi) * (1 - cphi * cphi) * (1 - cth2) / κ_perp :=
      rat_div_pos (Rat.mul_pos (Rat.mul_pos h1mc2 h1mc2) h1mt) hκ
    constructor
    · intro h
      exact Classical.byContradiction fun hle => by
        have : 0 ≤ ((1 - cphi * cphi) * (1 - cphi * cphi) * (1 - cth2) / κ_perp) *
            ((1 + cphi * cphi) / (cphi * cphi) - κ_perp * cot2) :=
          Rat.mul_nonneg (by grind) (by grind)
        grind
    · intro h
      have : 0 < ((1 - cphi * cphi) * (1 - cphi * cphi) * (1 - cth2) / κ_perp) *
          (κ_perp * cot2 - (1 + cphi * cphi) / (cphi * cphi)) :=
        Rat.mul_pos hfac_pos (by grind)
      grind

theorem thm_u3_1_jensen_relu_distribution_free {n : Nat}
    (p η : Fin n → Rat) (hp : IsProbDist p) (hmean : expect p η = 0) (s : Rat) :
    let gap := expect p (fun i => rmax (s + η i) 0) - rmax s 0
    0 ≤ gap ∧
    gap = (1 / 2 : Rat) * (expect p (fun i => rabs (s + η i)) - rabs s) ∧
    gap ≤ (1 / 2 : Rat) * expect p (fun i => rabs (η i)) ∧
    expect p (fun i => rmax (0 + η i) 0) - rmax 0 0 = (1 / 2 : Rat) * expect p (fun i => rabs (η i)) ∧
    gap * gap ≤ (1 / 4 : Rat) * expect p (fun i => η i * η i) := by
  intro gap
  have hrmax_id : ∀ x : Rat, rmax x 0 = (1 / 2 : Rat) * (x + rabs x) := by
    intro x; unfold rmax rabs; split <;> split <;> grind
  have hgap_eq : ∀ t : Rat,
      expect p (fun i => rmax (t + η i) 0) - rmax t 0 =
        (1 / 2 : Rat) * (expect p (fun i => rabs (t + η i)) - rabs t) := by
    intro t
    have h1 : expect p (fun i => rmax (t + η i) 0) =
        (1 / 2 : Rat) * (expect p (fun i => t + η i) + expect p (fun i => rabs (t + η i))) := by
      have hc : expect p (fun i => rmax (t + η i) 0) =
          expect p (fun i => (1 / 2 : Rat) * ((t + η i) + rabs (t + η i))) := by
        unfold expect; exact sumFin_congr (fun i => by dsimp only; rw [hrmax_id])
      rw [hc, expect_scale, expect_add]
    rw [h1, expect_add, expect_const hp, hmean, hrmax_id t]
    grind
  have hgap_nn : 0 ≤ gap := by
    have hlin : ∀ i : Fin n, s + η i ≤ rmax (s + η i) 0 := by
      intro i; unfold rmax; split <;> grind
    have h0 : ∀ i : Fin n, 0 ≤ rmax (s + η i) 0 := by
      intro i; unfold rmax; split <;> grind
    have hge1 : s ≤ expect p (fun i => rmax (s + η i) 0) := by
      calc s = s + 0 := by grind
        _ = expect p (fun _ => s) + expect p η := by rw [expect_const hp, hmean]
        _ = expect p (fun i => s + η i) := by rw [← expect_add]
        _ ≤ expect p (fun i => rmax (s + η i) 0) := expect_le_expect hp hlin
    have hge2 : 0 ≤ expect p (fun i => rmax (s + η i) 0) := expect_nonneg hp h0
    dsimp only [gap]
    by_cases hs : s ≤ 0
    · have hms : rmax s 0 = 0 := by unfold rmax; simp [hs]
      rw [hms]; grind
    · have hms : rmax s 0 = s := by unfold rmax; simp [hs]
      rw [hms]; grind
  have hgap_le : gap ≤ (1 / 2 : Rat) * expect p (fun i => rabs (η i)) := by
    dsimp only [gap]
    rw [hgap_eq s]
    have htri : ∀ i : Fin n, rabs (s + η i) ≤ rabs s + rabs (η i) := by
      intro i; unfold rabs; split <;> split <;> split <;> grind
    have he := expect_le_expect hp htri
    rw [expect_add, expect_const hp] at he
    grind
  have hzero : expect p (fun i => rmax (0 + η i) 0) - rmax 0 0 =
      (1 / 2 : Rat) * expect p (fun i => rabs (η i)) := by
    rw [hgap_eq 0]
    have h0 : rabs 0 = 0 := by unfold rabs; grind
    have hsum0 : expect p (fun i => rabs (0 + η i)) = expect p (fun i => rabs (η i)) := by
      unfold expect; exact sumFin_congr (fun i => by grind)
    rw [h0, hsum0]; grind
  have hvar : gap * gap ≤ (1 / 4 : Rat) * expect p (fun i => η i * η i) := by
    have habs_nn : 0 ≤ expect p (fun i => rabs (η i)) :=
      expect_nonneg hp (fun i => rabs_nonneg (η i))
    have hsq1 : gap * gap ≤ ((1 / 2 : Rat) * expect p (fun i => rabs (η i))) *
        ((1 / 2 : Rat) * expect p (fun i => rabs (η i))) := by
      have : 0 ≤ ((1 / 2 : Rat) * expect p (fun i => rabs (η i)) - gap) *
          ((1 / 2 : Rat) * expect p (fun i => rabs (η i)) + gap) :=
        Rat.mul_nonneg (by grind) (by grind)
      grind
    have hcs := expect_sq_ge_sq_expect hp (fun i => rabs (η i))
    have hsq_eq : expect p (fun i => rabs (η i) * rabs (η i)) = expect p (fun i => η i * η i) := by
      unfold expect; exact sumFin_congr (fun i => by dsimp only; rw [rabs_sq])
    rw [hsq_eq] at hcs
    grind
  exact ⟨hgap_nn, hgap_eq s, hgap_le, hzero, hvar⟩

/-! ### Group 5 (`U6.2`) Proofs -/

theorem thm_u6_2_ear_lipschitz_and_three_way_taxonomy {V : Nat}
    (P Q Q1 Q2 : Fin V → Rat) (S : Fin V → Bool)
    (hP : IsProbDist P) (hQ : IsProbDist Q) (hQ1 : IsProbDist Q1) (hQ2 : IsProbDist Q2) :
    rabs (earOverlap P Q1 - earOverlap P Q2) ≤ tvDist Q1 Q2 ∧
    tvDist Q1 Q2 ≤ 1 ∧
    0 ≤ earOverlap P Q - earUnnorm P Q S ∧
    earOverlap P Q - earUnnorm P Q S ≤ rmin (tailMass P S) (tailMass Q S) ∧
    rmin (tailMass P S) (tailMass Q S) ≤ tailMass P S ∧
    0 ≤ earL1 P Q S - earOverlap P Q ∧
    earL1 P Q S - earOverlap P Q ≤ (1 / 2 : Rat) * (tailMass P S + tailMass Q S) := by
  have hlips : rabs (earOverlap P Q1 - earOverlap P Q2) ≤ tvDist Q1 Q2 := by
    rw [ear_eq_one_sub_tv hP hQ1, ear_eq_one_sub_tv hP hQ2]
    unfold tvDist l1Dist
    have hsub1 : (1 - (1 / 2) * sumFin (fun i => rabs (P i - Q1 i))) -
        (1 - (1 / 2) * sumFin (fun i => rabs (P i - Q2 i))) =
        (1 / 2) * sumFin (fun i => rabs (P i - Q2 i) - rabs (P i - Q1 i)) := by
      rw [sumFin_sub]; grind
    rw [hsub1]
    have hle1 : sumFin (fun i => rabs (P i - Q2 i) - rabs (P i - Q1 i)) ≤
        sumFin (fun i => rabs (Q1 i - Q2 i)) :=
      sumFin_le_sumFin (fun i => by unfold rabs; split <;> split <;> split <;> grind)
    have hle2 : sumFin (fun i => rabs (P i - Q1 i) - rabs (P i - Q2 i)) ≤
        sumFin (fun i => rabs (Q1 i - Q2 i)) :=
      sumFin_le_sumFin (fun i => by unfold rabs; split <;> split <;> split <;> grind)
    have hneg : sumFin (fun i => rabs (P i - Q1 i) - rabs (P i - Q2 i)) =
        -sumFin (fun i => rabs (P i - Q2 i) - rabs (P i - Q1 i)) := by
      rw [sumFin_sub, sumFin_sub]; grind
    let d := (1 / 2 : Rat) * sumFin (fun i => rabs (P i - Q2 i) - rabs (P i - Q1 i))
    change rabs d ≤ (1 / 2 : Rat) * sumFin (fun i => rabs (Q1 i - Q2 i))
    by_cases hd : 0 ≤ d
    · have hr : rabs d = d := by unfold rabs; simp [hd]
      rw [hr]; dsimp only [d]; grind
    · have hr : rabs d = -d := by unfold rabs; simp [hd]
      rw [hr]; dsimp only [d]; grind
  have htv_le1 : tvDist Q1 Q2 ≤ 1 := by
    unfold tvDist l1Dist
    have htri : sumFin (fun i => rabs (Q1 i - Q2 i)) ≤ sumFin (fun i => Q1 i + Q2 i) :=
      sumFin_le_sumFin (fun i => by
        have h1 := hQ1.nonneg i; have h2 := hQ2.nonneg i
        unfold rabs; split <;> grind)
    rw [sumFin_add, hQ1.sum_eq_one, hQ2.sum_eq_one] at htri
    grind
  have htail_eq : ∀ (R : Fin V → Rat), IsProbDist R →
      tailMass R S = sumFin (fun v => if S v then 0 else R v) := by
    intro R hR
    unfold tailMass probEvent
    have hsplit : sumFin R = sumFin (fun v => if S v then R v else 0) +
        sumFin (fun v => if S v then 0 else R v) := by
      rw [← sumFin_add]
      exact sumFin_congr (fun v => by cases S v <;> simp <;> grind)
    rw [← hR.sum_eq_one, hsplit]; grind
  have hunnorm_diff : earOverlap P Q - earUnnorm P Q S =
      sumFin (fun v => if S v then 0 else rmin (P v) (Q v)) := by
    unfold earOverlap earUnnorm
    rw [← sumFin_sub]
    exact sumFin_congr (fun v => by cases S v <;> simp <;> grind)
  have hunnorm_nn : 0 ≤ earOverlap P Q - earUnnorm P Q S := by
    rw [hunnorm_diff]
    exact sumFin_nonneg (fun v => by
      cases S v
      · simp only [Bool.false_eq_true, ↓reduceIte]
        have h1 := hP.nonneg v; have h2 := hQ.nonneg v
        unfold rmin; split <;> grind
      · simp)
  have hunnorm_leP : earOverlap P Q - earUnnorm P Q S ≤ tailMass P S := by
    rw [hunnorm_diff, htail_eq P hP]
    exact sumFin_le_sumFin (fun v => by
      cases S v
      · simp only [Bool.false_eq_true, ↓reduceIte]
        unfold rmin; split <;> grind
      · simp)
  have hunnorm_leQ : earOverlap P Q - earUnnorm P Q S ≤ tailMass Q S := by
    rw [hunnorm_diff, htail_eq Q hQ]
    exact sumFin_le_sumFin (fun v => by
      cases S v
      · simp only [Bool.false_eq_true, ↓reduceIte]
        unfold rmin; split <;> grind
      · simp)
  have hunnorm_le : earOverlap P Q - earUnnorm P Q S ≤ rmin (tailMass P S) (tailMass Q S) := by
    unfold rmin; split <;> assumption
  have hrmin_le : rmin (tailMass P S) (tailMass Q S) ≤ tailMass P S := by
    unfold rmin; split <;> grind
  have hl1_diff : earL1 P Q S - earOverlap P Q =
      (1 / 2 : Rat) * sumFin (fun v => if S v then 0 else rabs (P v - Q v)) := by
    rw [ear_eq_one_sub_tv hP hQ]
    unfold earL1 tvDist l1Dist
    have hsplit : sumFin (fun v => rabs (P v - Q v)) -
        sumFin (fun v => if S v then rabs (P v - Q v) else 0) =
        sumFin (fun v => if S v then 0 else rabs (P v - Q v)) := by
      rw [← sumFin_sub]
      exact sumFin_congr (fun v => by cases S v <;> simp <;> grind)
    grind
  have hl1_nn : 0 ≤ earL1 P Q S - earOverlap P Q := by
    rw [hl1_diff]
    have hnn : 0 ≤ sumFin (fun v => if S v then 0 else rabs (P v - Q v)) :=
      sumFin_nonneg (fun v => by cases S v <;> simp [rabs_nonneg])
    grind
  have hl1_le : earL1 P Q S - earOverlap P Q ≤ (1 / 2 : Rat) * (tailMass P S + tailMass Q S) := by
    rw [hl1_diff, htail_eq P hP, htail_eq Q hQ, ← sumFin_add]
    have hle : sumFin (fun v => if S v then 0 else rabs (P v - Q v)) ≤
        sumFin (fun v => (if S v then 0 else P v) + (if S v then 0 else Q v)) :=
      sumFin_le_sumFin (fun v => by
        cases S v
        · simp only [Bool.false_eq_true, ↓reduceIte]
          have h1 := hP.nonneg v; have h2 := hQ.nonneg v
          unfold rabs; split <;> grind
        · simp; grind)
    grind
  exact ⟨hlips, htv_le1, hunnorm_nn, hunnorm_le, hrmin_le, hl1_nn, hl1_le⟩

theorem thm_u6_2_renorm_violation_and_boilerplate_inversion :
    IsProbDist P_renorm_ce ∧
    IsProbDist Q_renorm_ce ∧
    0 < probEvent P_renorm_ce S_renorm_ce ∧
    0 < probEvent Q_renorm_ce S_renorm_ce ∧
    earOverlap P_renorm_ce Q_renorm_ce = 3 / 10 ∧
    earRenorm P_renorm_ce Q_renorm_ce S_renorm_ce = 1 ∧
    rabs (earRenorm P_renorm_ce Q_renorm_ce S_renorm_ce - earOverlap P_renorm_ce Q_renorm_ce) = 7 / 10 ∧
    (1 / 2 : Rat) * (tailMass P_renorm_ce S_renorm_ce + tailMass Q_renorm_ce S_renorm_ce) = 11 / 20 ∧
    (2 / 5 : Rat) < rabs (earRenorm P_renorm_ce Q_renorm_ce S_renorm_ce - earOverlap P_renorm_ce Q_renorm_ce) ∧
    (1 / 2 : Rat) * (tailMass P_renorm_ce S_renorm_ce + tailMass Q_renorm_ce S_renorm_ce) <
      rabs (earRenorm P_renorm_ce Q_renorm_ce S_renorm_ce - earOverlap P_renorm_ce Q_renorm_ce) ∧
    (∀ (m b : Nat), 0 < m → m < b →
      let L : Rat := (b + m : Nat)
      let meanEAR_A : Rat := ((b : Rat) * 1 + (m : Rat) * (1 / 2 : Rat)) / L
      let meanEAR_B : Rat := ((b : Rat) * (1 / 2 : Rat) + (m : Rat) * 1) / L
      let pass_A : Rat := rpow (1 / 2 : Rat) m
      let pass_B : Rat := rpow 1 m
      meanEAR_B < meanEAR_A ∧
      pass_A / pass_B = rpow (1 / 2 : Rat) m ∧
      pass_A / pass_B < 1) := by
  have hP : IsProbDist P_renorm_ce :=
    ⟨fun i => by match i with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ => simp [P_renorm_ce]; grind,
     by simp [P_renorm_ce, sumFin]; grind⟩
  have hQ : IsProbDist Q_renorm_ce :=
    ⟨fun i => by match i with | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ => simp [Q_renorm_ce]; grind,
     by simp [Q_renorm_ce, sumFin]; grind⟩
  have hpS : probEvent P_renorm_ce S_renorm_ce = 4 / 5 := by
    simp [probEvent, P_renorm_ce, S_renorm_ce, sumFin]; grind
  have hqS : probEvent Q_renorm_ce S_renorm_ce = 1 / 10 := by
    simp [probEvent, Q_renorm_ce, S_renorm_ce, sumFin]; grind
  have hear : earOverlap P_renorm_ce Q_renorm_ce = 3 / 10 := by
    simp [earOverlap, P_renorm_ce, Q_renorm_ce, rmin, sumFin]; grind
  have hren : earRenorm P_renorm_ce Q_renorm_ce S_renorm_ce = 1 := by
    unfold earRenorm
    rw [hpS, hqS]
    simp [P_renorm_ce, Q_renorm_ce, S_renorm_ce, rmin, sumFin]; grind
  have hgap : rabs (earRenorm P_renorm_ce Q_renorm_ce S_renorm_ce -
      earOverlap P_renorm_ce Q_renorm_ce) = 7 / 10 := by
    rw [hren, hear]; unfold rabs; grind
  have htail : (1 / 2 : Rat) * (tailMass P_renorm_ce S_renorm_ce +
      tailMass Q_renorm_ce S_renorm_ce) = 11 / 20 := by
    unfold tailMass; rw [hpS, hqS]; grind
  refine ⟨hP, hQ, by rw [hpS]; grind, by rw [hqS]; grind, hear, hren, hgap, htail,
    by rw [hgap]; grind, by rw [htail, hgap]; grind, ?_⟩
  have hpow1_all : ∀ k : Nat, rpow (1 : Rat) k = 1 := by
    intro k
    induction k with
    | zero => rfl
    | succ n ih => simp [rpow, ih]
  intro m b hm hmb L meanEAR_A meanEAR_B pass_A pass_B
  have hL_pos : (0 : Rat) < L := nat_lt_rat_lt (by omega : 0 < b + m)
  have hmb_rat : (m : Rat) < (b : Rat) := nat_lt_rat_lt hmb
  have hmean : meanEAR_B < meanEAR_A := by
    unfold meanEAR_A meanEAR_B
    exact rat_div_lt_div_of_lt (by grind) hL_pos
  have hpassB : pass_B = 1 := hpow1_all m
  have hdiv : pass_A / pass_B = rpow (1 / 2 : Rat) m := by
    rw [hpassB]; dsimp only [pass_A]; grind
  have hlt1 : pass_A / pass_B < 1 := by
    rw [hdiv]
    have h1 := rpow_strict_mono_base (x := (1 / 2 : Rat)) (y := (1 : Rat))
      (by grind) (by grind) hm
    rw [hpow1_all m] at h1
    exact h1
  exact ⟨hmean, hdiv, hlt1⟩
