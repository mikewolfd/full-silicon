import XORTrellisDefs

/-!
# XORTrellisProofs
Complete Pure-`Init` Lean 4.36.0 proofs matching every frozen signature in `XORTrellisSpec.lean`
declaration-for-declaration (`fs-nf8i`).

ZERO Mathlib, ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO `Lean.ofReduceBool`.
Axioms strictly within `[propext, Classical.choice, Quot.sound]`.
-/

namespace XORTrellis

/-! ## Internal Helpers: `Bool` XOR & `xorRange` Algebra -/

private theorem xorRange_congr {f g : Nat → Bool} {n : Nat}
    (h : ∀ k, k < n → f k = g k) : xorRange f n = xorRange g n := by
  induction n with
  | zero => rfl
  | succ k ih =>
      simp only [xorRange]
      rw [ih (fun j hj => h j (Nat.lt_succ_of_lt hj)), h k (Nat.lt_succ_self k)]

private theorem xorRange_false (n : Nat) : xorRange (fun _ => false) n = false := by
  induction n with
  | zero => rfl
  | succ k ih => simp [xorRange, ih]

private theorem xorRange_xor (f g : Nat → Bool) (n : Nat) :
    xorRange (fun k => f k ^^ g k) n = (xorRange f n ^^ xorRange g n) := by
  induction n with
  | zero => rfl
  | succ k ih =>
      simp only [xorRange, ih]
      cases xorRange f k <;> cases xorRange g k <;> cases f k <;> cases g k <;> rfl

private theorem xorRange_add (f : Nat → Bool) (a b : Nat) :
    xorRange f (a + b) = (xorRange f a ^^ xorRange (fun k => f (a + k)) b) := by
  induction b with
  | zero => simp [xorRange]
  | succ k ih =>
      rw [← Nat.add_assoc, xorRange, ih, xorRange, Bool.xor_assoc]

private theorem xorRange_split (f : Nat → Bool) {n a b : Nat} (h : n = a + b) :
    xorRange f n = (xorRange f a ^^ xorRange (fun k => f (a + k)) b) := by
  rw [h]; exact xorRange_add f a b

private theorem xorRange_rev (f : Nat → Bool) (n : Nat) :
    xorRange (fun k => f (n - 1 - k)) n = xorRange f n := by
  induction n with
  | zero => rfl
  | succ m ih =>
      have hsplit : xorRange (fun k => f (m - k)) (1 + m) =
          (xorRange (fun k => f (m - k)) 1 ^^
            xorRange (fun k => f (m - (1 + k))) m) := xorRange_add (fun k => f (m - k)) 1 m
      have h1 : m + 1 = 1 + m := by omega
      have hlhs : xorRange (fun k => f (m + 1 - 1 - k)) (m + 1) =
          xorRange (fun k => f (m - k)) (1 + m) := by
        rw [h1]
        apply xorRange_congr
        intro k _
        congr 1; omega
      rw [hlhs, hsplit]
      have htail : xorRange (fun k => f (m - (1 + k))) m = xorRange f m := by
        have hEq : xorRange (fun k => f (m - (1 + k))) m =
            xorRange (fun k => f (m - 1 - k)) m := by
          apply xorRange_congr
          intro k _
          congr 1; omega
        rw [hEq, ih]
      rw [htail]
      simp only [xorRange, Bool.false_xor, Nat.sub_zero]
      rw [Bool.xor_comm]

private theorem xorFin_false {n : Nat} : xorFin (fun _ : Fin n => false) = false := by
  unfold xorFin
  have h : xorRange (fun i => if h : i < n then false else false) n =
      xorRange (fun _ => false) n := by
    apply xorRange_congr; intro k hk; simp [hk]
  rw [h, xorRange_false]

private theorem xorFin_xor {n : Nat} (f g : Fin n → Bool) :
    xorFin (fun i => f i ^^ g i) = (xorFin f ^^ xorFin g) := by
  unfold xorFin
  have h : xorRange (fun i => if h : i < n then f ⟨i, h⟩ ^^ g ⟨i, h⟩ else false) n =
      xorRange (fun i =>
        (if h : i < n then f ⟨i, h⟩ else false) ^^ (if h : i < n then g ⟨i, h⟩ else false)) n := by
    apply xorRange_congr
    intro k hk; simp [hk]
  rw [h, xorRange_xor]

private theorem cycSub_zero {N : Nat} (hN : 0 < N) (t : Fin N) :
    cycSub hN t 0 = t := by
  apply Fin.ext
  change (t.val + (N - 0 % N)) % N = t.val
  rw [Nat.zero_mod, Nat.sub_zero, Nat.add_mod_right, Nat.mod_eq_of_lt t.isLt]

private theorem cycSub_add {N : Nat} (hN : 0 < N) (t : Fin N) (a b : Nat) :
    cycSub hN (cycSub hN t a) b = cycSub hN t (a + b) := by
  apply Fin.ext
  change ((t.val + (N - a % N)) % N + (N - b % N)) % N = (t.val + (N - (a + b) % N)) % N
  have ha : a % N < N := Nat.mod_lt a hN
  have hb : b % N < N := Nat.mod_lt b hN
  have hab : (a + b) % N < N := Nat.mod_lt (a + b) hN
  rw [Nat.mod_add_mod]
  have hmod : (t.val + (N - a % N) + (N - b % N) + (a + b)) % N =
      (t.val + (N - (a + b) % N) + (a + b)) % N := by
    have haD : N * (a / N) + a % N = a := Nat.div_add_mod a N
    have hbD : N * (b / N) + b % N = b := Nat.div_add_mod b N
    have habD : N * ((a + b) / N) + (a + b) % N = a + b := Nat.div_add_mod (a + b) N
    have hL : t.val + (N - a % N) + (N - b % N) + (a + b) =
        t.val + (2 + a / N + b / N) * N := by
      have hexp : (2 + a / N + b / N) * N = N + N + N * (a / N) + N * (b / N) := by
        rw [Nat.add_mul, Nat.add_mul, Nat.mul_comm (a / N) N, Nat.mul_comm (b / N) N]
        omega
      omega
    have hR : t.val + (N - (a + b) % N) + (a + b) =
        t.val + (1 + (a + b) / N) * N := by
      have hexp : (1 + (a + b) / N) * N = N + N * ((a + b) / N) := by
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm ((a + b) / N) N]
      omega
    rw [hL, hR, Nat.add_mul_mod_self_right, Nat.add_mul_mod_self_right]
  have hEqMod : ∀ u v c : Nat, (u + c) % N = (v + c) % N → u % N = v % N := by
    intro u v c h
    have hc : c % N < N := Nat.mod_lt c hN
    have hcD : N * (c / N) + c % N = c := Nat.div_add_mod c N
    have hexp : (1 + c / N) * N = N + N * (c / N) := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (c / N) N]
    have hu : (u + c + (N - c % N)) % N = u % N := by
      have h1 : u + c + (N - c % N) = u + (1 + c / N) * N := by omega
      rw [h1, Nat.add_mul_mod_self_right]
    have hv : (v + c + (N - c % N)) % N = v % N := by
      have h1 : v + c + (N - c % N) = v + (1 + c / N) * N := by omega
      rw [h1, Nat.add_mul_mod_self_right]
    rw [← hu, ← hv, ← Nat.mod_add_mod (u + c), h, Nat.mod_add_mod]
  exact hEqMod _ _ (a + b) hmod

private theorem cycSub_mod {N : Nat} (hN : 0 < N) (t : Fin N) (d : Nat) :
    cycSub hN t (d % N) = cycSub hN t d := by
  apply Fin.ext
  change (t.val + (N - (d % N) % N)) % N = (t.val + (N - d % N)) % N
  rw [Nat.mod_mod]

private theorem xorRange_cycSub_eq_xorFin {N : Nat} (hN : 0 < N)
    (y : Fin N → Bool) (t : Fin N) :
    xorRange (fun d => y (cycSub hN t d)) N = xorFin y := by
  have ht : t.val < N := t.isLt
  have hsplit : N = (t.val + 1) + (N - 1 - t.val) := by omega
  have hL : xorRange (fun d => y (cycSub hN t d)) N =
      (xorRange (fun d => y (cycSub hN t d)) (t.val + 1) ^^
        xorRange (fun k => y (cycSub hN t ((t.val + 1) + k))) (N - 1 - t.val)) :=
    xorRange_split (fun d => y (cycSub hN t d)) hsplit
  have hSeg1 : xorRange (fun d => y (cycSub hN t d)) (t.val + 1) =
      xorRange (fun i => if h : i < N then y ⟨i, h⟩ else false) (t.val + 1) := by
    rw [← xorRange_rev (fun i => if h : i < N then y ⟨i, h⟩ else false) (t.val + 1)]
    apply xorRange_congr
    intro d hd
    have hlt : t.val - d < N := by omega
    have hidx : cycSub hN t d = ⟨t.val - d, hlt⟩ := by
      apply Fin.ext
      change (t.val + (N - d % N)) % N = t.val - d
      have hdlt : d < N := by omega
      rw [Nat.mod_eq_of_lt hdlt]
      have h1 : t.val + (N - d) = (t.val - d) + N := by omega
      rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt hlt]
    have hsub : t.val + 1 - 1 - d = t.val - d := by omega
    rw [hidx, hsub]
    simp [hlt]
  have hSeg2 : xorRange (fun k => y (cycSub hN t ((t.val + 1) + k))) (N - 1 - t.val) =
      xorRange (fun k =>
        if h : (t.val + 1) + k < N then y ⟨(t.val + 1) + k, h⟩ else false) (N - 1 - t.val) := by
    rw [← xorRange_rev (fun k =>
      if h : (t.val + 1) + k < N then y ⟨(t.val + 1) + k, h⟩ else false) (N - 1 - t.val)]
    apply xorRange_congr
    intro k hk
    have hlt : N - 1 - k < N := by omega
    have hlt2 : (t.val + 1) + (N - 1 - t.val - 1 - k) < N := by omega
    have hsub : (t.val + 1) + (N - 1 - t.val - 1 - k) = N - 1 - k := by omega
    have hidx : cycSub hN t ((t.val + 1) + k) = ⟨N - 1 - k, hlt⟩ := by
      apply Fin.ext
      change (t.val + (N - ((t.val + 1) + k) % N)) % N = N - 1 - k
      have hdlt : (t.val + 1) + k < N := by omega
      rw [Nat.mod_eq_of_lt hdlt]
      have h1 : t.val + (N - ((t.val + 1) + k)) = N - 1 - k := by omega
      rw [h1, Nat.mod_eq_of_lt hlt]
    simp only [hlt2, ↓reduceDIte]
    rw [hidx]
    congr 1
    exact Fin.ext hsub.symm
  rw [hL, hSeg1, hSeg2]
  unfold xorFin
  rw [xorRange_split (fun i => if h : i < N then y ⟨i, h⟩ else false) hsplit]

private theorem xorFin_cycSub_eq {N : Nat} (hN : 0 < N) (y : Fin N → Bool) (d : Nat) :
    xorFin (fun t : Fin N => y (cycSub hN t d)) = xorFin y := by
  have hd : d % N < N := Nat.mod_lt d hN
  have hsplit : N = (d % N) + (N - d % N) := by omega
  have hsplit2 : N = (N - d % N) + (d % N) := by omega
  unfold xorFin
  rw [xorRange_split _ hsplit, xorRange_split _ hsplit2, Bool.xor_comm]
  congr 1
  · apply xorRange_congr
    intro k hk
    have hkN : d % N + k < N := by omega
    have hidx : cycSub hN ⟨d % N + k, hkN⟩ d = ⟨k, by omega⟩ := by
      apply Fin.ext
      change (d % N + k + (N - d % N)) % N = k
      have hsum : d % N + k + (N - d % N) = k + N := by omega
      rw [hsum, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    have hlt2 : k < N := by omega
    simp [hkN, hlt2, hidx]
  · apply xorRange_congr
    intro k hk
    have hkN : k < N := by omega
    have hidx : cycSub hN ⟨k, hkN⟩ d = ⟨(N - d % N) + k, by omega⟩ := by
      apply Fin.ext
      change (k + (N - d % N)) % N = (N - d % N) + k
      have hlt : (N - d % N) + k < N := by omega
      rw [Nat.add_comm, Nat.mod_eq_of_lt hlt]
    have hlt2 : (N - d % N) + k < N := by omega
    simp [hkN, hlt2, hidx]

/-! ## Part 1 Proofs: Causal & Cyclic Filters, Zero Gain, & Production Masks -/

private theorem causalInvAux_left_inv {N m : Nat} (taps : Nat → Bool) (init : Fin m → Bool)
    (ht0 : taps 0 = true) (x : Fin N → Bool) :
    ∀ (t : Nat) (ht : t < N), causalInvAux taps init (causalFilter taps init x) t ht = x ⟨t, ht⟩ := by
  intro t
  induction t using Nat.strongRecOn with
  | ind t ih =>
      intro ht
      rw [causalInvAux]
      have hpast : causalInvPast taps init t
          (fun j hj => causalInvAux taps init (causalFilter taps init x) j (Nat.lt_trans hj ht)) =
          causalPastXor taps init x t := by
        unfold causalInvPast causalPastXor
        apply xorRange_congr
        intro k _
        dsimp only
        split
        · split
          · rename_i hdt
            have hlt : t - (k + 1) < N := by omega
            simp only [hlt, ↓reduceDIte]
            exact ih (t - (k + 1)) (by omega) hlt
          · rfl
        · rfl
      rw [hpast]
      unfold causalFilter
      simp only [ht0, ↓reduceIte]
      rw [Bool.xor_assoc, Bool.xor_self, Bool.xor_false]

private theorem causalInvAux_right_inv {N m : Nat} (taps : Nat → Bool) (init : Fin m → Bool)
    (ht0 : taps 0 = true) (y : Fin N → Bool) (t : Fin N) :
    causalFilter taps init (causalInv taps init y) t = y t := by
  unfold causalFilter
  simp only [ht0, ↓reduceIte]
  unfold causalInv
  rw [causalInvAux]
  have hpast : causalInvPast taps init t.val
      (fun j hj => causalInvAux taps init y j (Nat.lt_trans hj t.isLt)) =
      causalPastXor taps init (fun i => causalInvAux taps init y i.val i.isLt) t.val := by
    unfold causalInvPast causalPastXor
    apply xorRange_congr
    intro k _
    dsimp only
    split
    · split
      · rename_i hdt
        have hlt : t.val - (k + 1) < N := by omega
        simp [hlt]
      · rfl
    · rfl
  rw [hpast, Bool.xor_assoc, Bool.xor_self, Bool.xor_false]

theorem causal_rate11_filter_bijection_F2N
    {N m : Nat} (taps : Nat → Bool) (init : Fin m → Bool)
    (ht0 : taps 0 = true) :
    (∀ (x : Fin N → Bool) (t : Fin N),
      causalInv taps init (causalFilter taps init x) t = x t) ∧
    (∀ (y : Fin N → Bool) (t : Fin N),
      causalFilter taps init (causalInv taps init y) t = y t) := by
  refine ⟨?_, ?_⟩
  · intro x t
    exact causalInvAux_left_inv taps init ht0 x t.val t.isLt
  · intro y t
    exact causalInvAux_right_inv taps init ht0 y t

theorem causal_rate11_zero_coding_gain_and_8x_state_waste
    {N m : Nat} {β : Type} (taps : Nat → Bool) (init : Fin m → Bool)
    (ht0 : taps 0 = true)
    (J : (Fin N → Bool) → β → Rat)
    (s_c01 : Nat) :
    (∀ r : Rat,
      (∃ (x : Fin N → Bool) (c : β), J (causalFilter taps init x) c = r) ↔
      (∃ (x : Fin N → Bool) (c : β), J x c = r)) ∧
    (∀ r : Rat,
      (∃ (x : Fin N → Bool) (c : β), J (causalFilter taps init x) c ≤ r) ↔
      (∃ (x : Fin N → Bool) (c : β), J x c ≤ r)) ∧
    2 ^ (s_c01 + 3) = 8 * 2 ^ s_c01 ∧
    (s_c01 + 3 = 10 → 2 ^ s_c01 = 128 ∧ 8 * 2 ^ s_c01 = 1024) := by
  have hbij := causal_rate11_filter_bijection_F2N (N := N) taps init ht0
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro r
    constructor
    · rintro ⟨x, c, h⟩; exact ⟨causalFilter taps init x, c, h⟩
    · rintro ⟨y, c, h⟩
      refine ⟨causalInv taps init y, c, ?_⟩
      have hfun : causalFilter taps init (causalInv taps init y) = y :=
        funext (fun t => hbij.2 y t)
      rw [hfun]; exact h
  · intro r
    constructor
    · rintro ⟨x, c, h⟩; exact ⟨causalFilter taps init x, c, h⟩
    · rintro ⟨y, c, h⟩
      refine ⟨causalInv taps init y, c, ?_⟩
      have hfun : causalFilter taps init (causalInv taps init y) = y :=
        funext (fun t => hbij.2 y t)
      rw [hfun]; exact h
  · rw [Nat.pow_add]; omega
  · intro h10
    have hs : s_c01 = 7 := by omega
    subst hs; decide

theorem causal_delayed_filter_negctrl
    {k m : Nat} (taps : Nat → Bool) (init : Fin m → Bool)
    (ht0 : taps 0 = false) :
    let N := k + 1
    let x0 : Fin N → Bool := fun _ => false
    let x1 : Fin N → Bool := fun i => decide (i.val = k)
    x0 ≠ x1 ∧
    (∀ t : Fin N, causalFilter taps init x0 t = causalFilter taps init x1 t) := by
  refine ⟨?_, ?_⟩
  · intro h
    have hval := congrFun h ⟨k, Nat.lt_succ_self k⟩
    simp at hval
  · intro t
    unfold causalFilter
    simp only [ht0, Bool.false_eq_true, ↓reduceIte]
    congr 1
    unfold causalPastXor
    apply xorRange_congr
    intro j _
    dsimp only
    split
    · split
      · rename_i hdt
        have hlt : t.val - (j + 1) < k + 1 := by omega
        have hne : t.val - (j + 1) ≠ k := by omega
        simp [hlt, hne]
      · rfl
    · rfl

theorem cyclic_even_weight_obstruction
    {N L : Nat} (hN : 0 < N) (taps : Fin L → Bool)
    (heven : xorFin taps = false) :
    let x0 : Fin N → Bool := fun _ => false
    let x1 : Fin N → Bool := fun _ => true
    x0 ≠ x1 ∧
    (∀ t : Fin N, cyclicFilter hN taps x0 t = false) ∧
    (∀ t : Fin N, cyclicFilter hN taps x1 t = false) ∧
    (∀ t : Fin N, cyclicFilter hN taps x0 t = cyclicFilter hN taps x1 t) := by
  have hx0 : ∀ t : Fin N, cyclicFilter hN taps (fun _ => false) t = false := by
    intro t
    unfold cyclicFilter
    have h : (fun d : Fin L => if taps d then false else false) = (fun _ => false) := by
      funext d; cases taps d <;> rfl
    rw [h]; exact xorFin_false
  have hx1 : ∀ t : Fin N, cyclicFilter hN taps (fun _ => true) t = false := by
    intro t
    unfold cyclicFilter
    have h : (fun d : Fin L => if taps d then true else false) = taps := by
      funext d; cases taps d <;> rfl
    rw [h]; exact heven
  refine ⟨?_, hx0, hx1, ?_⟩
  · intro h
    have hval := congrFun h ⟨0, hN⟩
    simp at hval
  · intro t; rw [hx0 t, hx1 t]

private theorem xorRange_triple_group (f : Nat → Bool) (r : Nat) :
    xorRange (fun j => f (3 * j) ^^ f (3 * j + 1) ^^ f (3 * j + 2)) r =
      xorRange f (3 * r) := by
  induction r with
  | zero => rfl
  | succ m ih =>
      have h3 : 3 * (m + 1) = 3 * m + 3 := by omega
      rw [xorRange, ih, h3]
      simp only [xorRange, Bool.xor_assoc]

private theorem cyclicFilter1XX2_stride3 (q : Nat) (y : Fin (3 * q + 2) → Bool)
    (t : Fin (3 * q + 2)) :
    cyclicFilter1XX2 (by omega) (cyclicStride3Sum q y) t = (xorFin y ^^ y t) := by
  have hN : 0 < 3 * q + 2 := by omega
  unfold cyclicFilter1XX2 cyclicStride3Sum
  rw [← xorRange_xor, ← xorRange_xor]
  have hgroup :
      xorRange (fun j =>
        y (cycSub hN t (3 * j)) ^^
        y (cycSub hN (cycSub hN t 1) (3 * j)) ^^
        y (cycSub hN (cycSub hN t 2) (3 * j))) (q + 1) =
      xorRange (fun j =>
        y (cycSub hN t (3 * j)) ^^
        y (cycSub hN t (3 * j + 1)) ^^
        y (cycSub hN t (3 * j + 2))) (q + 1) := by
    apply xorRange_congr
    intro j _
    rw [cycSub_add, cycSub_add]
    have h1 : 1 + 3 * j = 3 * j + 1 := by omega
    have h2 : 2 + 3 * j = 3 * j + 2 := by omega
    rw [h1, h2]
  rw [hgroup, xorRange_triple_group (fun d => y (cycSub hN t d)) (q + 1)]
  have h3q3 : 3 * (q + 1) = (3 * q + 2) + 1 := by omega
  rw [h3q3, xorRange, xorRange_cycSub_eq_xorFin hN y t]
  have hlast : cycSub hN t (3 * q + 2) = t := by
    rw [← cycSub_mod, Nat.mod_self, cycSub_zero]
  rw [hlast]

private theorem xorFin_cyclicFilter1XX2 {N : Nat} (hN : 0 < N) (x : Fin N → Bool) :
    xorFin (cyclicFilter1XX2 hN x) = xorFin x := by
  unfold cyclicFilter1XX2
  rw [xorFin_xor, xorFin_xor, xorFin_cycSub_eq hN x 1, xorFin_cycSub_eq hN x 2]
  cases xorFin x <;> rfl

private theorem cyclicStride3Sum_cyclicFilter1XX2 (q : Nat) (x : Fin (3 * q + 2) → Bool)
    (t : Fin (3 * q + 2)) :
    cyclicStride3Sum q (cyclicFilter1XX2 (by omega) x) t = (xorFin x ^^ x t) := by
  have hN : 0 < 3 * q + 2 := by omega
  unfold cyclicStride3Sum cyclicFilter1XX2
  have hgroup :
      xorRange (fun j =>
        x (cycSub hN t (3 * j)) ^^
        x (cycSub hN (cycSub hN t (3 * j)) 1) ^^
        x (cycSub hN (cycSub hN t (3 * j)) 2)) (q + 1) =
      xorRange (fun j =>
        x (cycSub hN t (3 * j)) ^^
        x (cycSub hN t (3 * j + 1)) ^^
        x (cycSub hN t (3 * j + 2))) (q + 1) := by
    apply xorRange_congr
    intro j _
    rw [cycSub_add, cycSub_add]
  rw [hgroup, xorRange_triple_group (fun d => x (cycSub hN t d)) (q + 1)]
  have h3q3 : 3 * (q + 1) = (3 * q + 2) + 1 := by omega
  rw [h3q3, xorRange, xorRange_cycSub_eq_xorFin hN x t]
  have hlast : cycSub hN t (3 * q + 2) = t := by
    rw [← cycSub_mod, Nat.mod_self, cycSub_zero]
  rw [hlast]

theorem cyclic_1_x_x2_bijection_and_zero_gain_for_3q_plus_2
    {β : Type} (q : Nat)
    (J : (Fin (3 * q + 2) → Bool) → β → Rat) :
    (∀ (x : Fin (3 * q + 2) → Bool) (t : Fin (3 * q + 2)),
      cyclicInv3q2 q (cyclicFilter1XX2 (by omega) x) t = x t) ∧
    (∀ (y : Fin (3 * q + 2) → Bool) (t : Fin (3 * q + 2)),
      cyclicFilter1XX2 (by omega) (cyclicInv3q2 q y) t = y t) ∧
    (∀ r : Rat,
      (∃ (x : Fin (3 * q + 2) → Bool) (c : β),
        J (cyclicFilter1XX2 (by omega) x) c = r) ↔
      (∃ (x : Fin (3 * q + 2) → Bool) (c : β), J x c = r)) ∧
    3 * 42 + 2 = 128 := by
  have hleft : ∀ (x : Fin (3 * q + 2) → Bool) (t : Fin (3 * q + 2)),
      cyclicInv3q2 q (cyclicFilter1XX2 (by omega) x) t = x t := by
    intro x t
    unfold cyclicInv3q2
    rw [xorFin_cyclicFilter1XX2, cyclicStride3Sum_cyclicFilter1XX2]
    cases xorFin x <;> cases x t <;> rfl
  have hright : ∀ (y : Fin (3 * q + 2) → Bool) (t : Fin (3 * q + 2)),
      cyclicFilter1XX2 (by omega) (cyclicInv3q2 q y) t = y t := by
    intro y t
    have hsplit : cyclicFilter1XX2 (by omega) (cyclicInv3q2 q y) t =
        (cyclicFilter1XX2 (by omega) (fun _ => xorFin y) t ^^
        cyclicFilter1XX2 (by omega) (cyclicStride3Sum q y) t) := by
      unfold cyclicFilter1XX2 cyclicInv3q2
      cases xorFin y <;> cases cyclicStride3Sum q y t <;>
        cases cyclicStride3Sum q y (cycSub (by omega) t 1) <;>
        cases cyclicStride3Sum q y (cycSub (by omega) t 2) <;> rfl
    have hconst : cyclicFilter1XX2 (by omega) (fun _ => xorFin y) t = xorFin y := by
      unfold cyclicFilter1XX2
      cases xorFin y <;> rfl
    rw [hsplit, hconst, cyclicFilter1XX2_stride3]
    cases xorFin y <;> cases y t <;> rfl
  refine ⟨hleft, hright, ?_, by decide⟩
  intro r
  constructor
  · rintro ⟨x, c, h⟩; exact ⟨cyclicFilter1XX2 (by omega) x, c, h⟩
  · rintro ⟨y, c, h⟩
    refine ⟨cyclicInv3q2 q y, c, ?_⟩
    have hfun : cyclicFilter1XX2 (by omega) (cyclicInv3q2 q y) = y :=
      funext (fun t => hright y t)
    rw [hfun]; exact h

theorem cyclic_1_x_x2_div3_negctrl :
    let x0 : Fin 3 → Bool := fun _ => false
    let x1 : Fin 3 → Bool := fun i => decide (i.val < 2)
    x0 ≠ x1 ∧
    (∀ t : Fin 3, cyclicFilter1XX2 (by omega) x0 t = false) ∧
    (∀ t : Fin 3, cyclicFilter1XX2 (by omega) x1 t = false) := by
  refine ⟨?_, ?_, ?_⟩
  · intro h
    have hv := congrFun h ⟨0, by decide⟩
    simp at hv
  · exact (by decide : ∀ t : Fin 3, cyclicFilter1XX2 (by omega) (fun _ => false) t = false)
  · exact (by decide : ∀ t : Fin 3, cyclicFilter1XX2 (by omega) (fun i => decide (i.val < 2)) t = false)

/-! ### Algebraic `256/256` Uniform Occupancy Proof (Zero Brute-Force Recursion) -/

private def xort3HighMask (q : Nat) : Nat :=
  let hp := ((q >>> 3) ^^^ (q >>> 6)) &&& 3
  let hb := (q ^^^ (q >>> 5)) &&& 3
  (hp <<< 2) ||| hb

private theorem and_three_lt_four (n : Nat) : (n &&& 3) < 4 := by
  have h : (n &&& 3) = n % 4 := by
    have hpow : (3 : Nat) = 2 ^ 2 - 1 := by decide
    rw [hpow, Nat.and_two_pow_sub_one_eq_mod]
  rw [h]
  exact Nat.mod_lt n (by omega)

private theorem xor_and_three (a b : Nat) :
    ((a ^^^ b) &&& 3) = ((a &&& 3) ^^^ (b &&& 3)) := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_and, Nat.testBit_xor]
  cases a.testBit i <;> cases b.testBit i <;> cases (3 : Nat).testBit i <;> rfl

private theorem mul4_add_and_three (a b : Nat) :
    ((4 * a + b) &&& 3) = (b &&& 3) := by
  have hpow : (3 : Nat) = 2 ^ 2 - 1 := by decide
  rw [hpow, Nat.and_two_pow_sub_one_eq_mod, Nat.and_two_pow_sub_one_eq_mod]
  omega

private theorem xort3CosetIdx16_block_xor (q r : Nat) (hr : r < 16) :
    xort3CosetIdx16 (16 * q + r) = r ^^^ xort3HighMask q := by
  unfold xort3CosetIdx16 xort3HighMask
  have h1 : (16 * q + r) >>> 2 = 4 * q + (r >>> 2) := by
    simp only [Nat.shiftRight_eq_div_pow]; omega
  have h2 : (16 * q + r) >>> 4 = q := by
    simp only [Nat.shiftRight_eq_div_pow]; omega
  have h3 : (16 * q + r) >>> 7 = q >>> 3 := by
    simp only [Nat.shiftRight_eq_div_pow]; omega
  have h4 : (16 * q + r) >>> 9 = q >>> 5 := by
    simp only [Nat.shiftRight_eq_div_pow]; omega
  have h5 : (16 * q + r) >>> 10 = q >>> 6 := by
    simp only [Nat.shiftRight_eq_div_pow]; omega
  rw [h1, h2, h3, h4, h5]
  dsimp only
  have hpk :
      (((4 * q + (r >>> 2)) ^^^ (q >>> 3) ^^^ (q >>> 6)) &&& 3) =
      (((r >>> 2) &&& 3) ^^^ (((q >>> 3) ^^^ (q >>> 6)) &&& 3)) := by
    rw [Nat.xor_assoc, xor_and_three, mul4_add_and_three]
  have hbk :
      (((16 * q + r) ^^^ q ^^^ (q >>> 5)) &&& 3) =
      ((r &&& 3) ^^^ ((q ^^^ (q >>> 5)) &&& 3)) := by
    have h16 : 16 * q + r = 4 * (4 * q) + r := by omega
    rw [h16, Nat.xor_assoc, xor_and_three, mul4_add_and_three]
  rw [hpk, hbk]
  have hhp : (((q >>> 3) ^^^ (q >>> 6)) &&& 3) < 4 := and_three_lt_four _
  have hhb : ((q ^^^ (q >>> 5)) &&& 3) < 4 := and_three_lt_four _
  generalize (((q >>> 3) ^^^ (q >>> 6)) &&& 3) = hp at hhp ⊢
  generalize ((q ^^^ (q >>> 5)) &&& 3) = hb at hhb ⊢
  have hfin : ∀ (rv : Fin 16) (p b : Fin 4),
      ((((rv.val >>> 2) &&& 3) ^^^ p.val) <<< 2 ||| ((rv.val &&& 3) ^^^ b.val)) =
        rv.val ^^^ ((p.val <<< 2) ||| b.val) := by
    decide
  exact hfin ⟨r, hr⟩ ⟨hp, hhp⟩ ⟨hb, hhb⟩

private theorem xort3HighMask_lt16 (q : Nat) : xort3HighMask q < 16 := by
  unfold xort3HighMask
  have ha := and_three_lt_four ((q >>> 3) ^^^ (q >>> 6))
  have hb := and_three_lt_four (q ^^^ (q >>> 5))
  generalize (((q >>> 3) ^^^ (q >>> 6)) &&& 3) = a at ha ⊢
  generalize ((q ^^^ (q >>> 5)) &&& 3) = b at hb ⊢
  have hfin : ∀ (x y : Fin 4), ((x.val <<< 2) ||| y.val) < 16 := by decide
  exact hfin ⟨a, ha⟩ ⟨b, hb⟩

private def countXor16 (c m : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => countXor16 c m n + if (n ^^^ m) = c then 1 else 0

private theorem countXor16_16_eq_one : ∀ c : Fin 16, ∀ m : Fin 16, countXor16 c.val m.val 16 = 1 := by
  decide

private theorem countCoset_block16 (c q : Nat) :
    ∀ k ≤ 16, countCoset c (16 * q + k) = countCoset c (16 * q) + countXor16 c (xort3HighMask q) k := by
  intro k
  induction k with
  | zero => intro _; simp [countXor16]
  | succ j ih =>
      intro hj
      have hj16 : j < 16 := by omega
      have h1 : 16 * q + (j + 1) = (16 * q + j) + 1 := by omega
      rw [h1, countCoset, ih (by omega), countXor16, xort3CosetIdx16_block_xor q j hj16]
      omega

private theorem countCoset_mul16 (c q : Nat) (hc : c < 16) :
    countCoset c (16 * q) = q := by
  induction q with
  | zero => rfl
  | succ m ih =>
      have h1 : 16 * (m + 1) = 16 * m + 16 := by omega
      rw [h1, countCoset_block16 c m 16 (Nat.le_refl 16), ih]
      have hm16 := xort3HighMask_lt16 m
      have h16 : countXor16 c (xort3HighMask m) 16 = 1 :=
        countXor16_16_eq_one ⟨c, hc⟩ ⟨xort3HighMask m, hm16⟩
      rw [h16]

private theorem countPal_eq_countCoset (idx : Nat) (hidx : idx < 32) (n : Nat) :
    countPal idx n = countCoset (((idx >>> 3) <<< 2) ||| (idx &&& 3)) n := by
  have hbit : ∀ t : Nat,
      (if xort3PalIdx32 t false = idx then 1 else 0) +
      (if xort3PalIdx32 t true = idx then 1 else 0) =
      (if xort3CosetIdx16 t = (((idx >>> 3) <<< 2) ||| (idx &&& 3)) then 1 else 0) := by
    intro t
    unfold xort3PalIdx32 xort3CosetIdx16
    dsimp only
    have hpk : (((t >>> 2) ^^^ (t >>> 7) ^^^ (t >>> 10)) &&& 3) < 4 := and_three_lt_four _
    have hbk : ((t ^^^ (t >>> 4) ^^^ (t >>> 9)) &&& 3) < 4 := and_three_lt_four _
    generalize (((t >>> 2) ^^^ (t >>> 7) ^^^ (t >>> 10)) &&& 3) = pk at hpk ⊢
    generalize ((t ^^^ (t >>> 4) ^^^ (t >>> 9)) &&& 3) = bk at hbk ⊢
    have hfin : ∀ (p b : Fin 4) (i : Fin 32),
        (if ((p.val <<< 3) ||| (0 <<< 2) ||| b.val) = i.val then 1 else 0) +
        (if ((p.val <<< 3) ||| (1 <<< 2) ||| b.val) = i.val then 1 else 0) =
        (if ((p.val <<< 2) ||| b.val) = (((i.val >>> 3) <<< 2) ||| (i.val &&& 3)) then 1 else 0) := by
      decide
    exact hfin ⟨pk, hpk⟩ ⟨bk, hbk⟩ ⟨idx, hidx⟩
  induction n with
  | zero => rfl
  | succ k ih =>
      simp only [countPal, countCoset, ih]
      have hb := hbit k
      omega

theorem xort_production_masks_and_ub2_uniform_occupancy :
    (0x2112 = (0x1089 <<< 1)) ∧
    (0x0112 = (0x0089 <<< 1)) ∧
    (0x0A24 = ((0x0089 <<< 2) ^^^ 0x0800)) ∧
    (0x0246 = (0x0123 <<< 1)) ∧
    (0x0292 = (0x0149 <<< 1)) ∧
    (∀ c : Fin 16, countCoset c.val 4096 = 256) ∧
    (∀ idx : Fin 32, countPal idx.val 4096 = 256) ∧
    (((36 * 8 : Nat) : Rat) / 128 = (9 : Rat) / 4) ∧
    (((52 * 8 : Nat) : Rat) / 128 = (13 : Rat) / 4) := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, ?_, ?_, by grind, by grind⟩
  · intro c
    exact countCoset_mul16 c.val 256 c.isLt
  · intro idx
    rw [countPal_eq_countCoset idx.val idx.isLt 4096]
    have hc : (((idx.val >>> 3) <<< 2) ||| (idx.val &&& 3)) < 16 := by
      have hfin : ∀ i : Fin 32, (((i.val >>> 3) <<< 2) ||| (i.val &&& 3)) < 16 := by decide
      exact hfin idx
    exact countCoset_mul16 _ 256 hc

/-! ## Part 2 Proofs: Apple Silicon `M = 1` Lane-Cycle Roofline Separation -/

private theorem rat_div_le_div_iff {a b c d : Rat} (hb : 0 < b) (hd : 0 < d) :
    a / b ≤ c / d ↔ a * d ≤ c * b := by
  have hb0 : b ≠ 0 := by grind
  have hd0 : d ≠ 0 := by grind
  have hbd : 0 < b * d := Rat.mul_pos hb hd
  constructor
  · intro h
    have hmul : (a / b) * (b * d) ≤ (c / d) * (b * d) := by
      have hdiff : 0 ≤ (c / d - a / b) * (b * d) := Rat.mul_nonneg (by grind) (by grind)
      grind
    have hl : (a / b) * (b * d) = a * d := by
      rw [Rat.div_def, Rat.mul_assoc, ← Rat.mul_assoc b⁻¹, Rat.inv_mul_cancel b hb0, Rat.one_mul]
    have hr : (c / d) * (b * d) = c * b := by
      rw [Rat.div_def, Rat.mul_comm b d, Rat.mul_assoc, ← Rat.mul_assoc d⁻¹,
        Rat.inv_mul_cancel d hd0, Rat.one_mul]
    rw [hl, hr] at hmul
    exact hmul
  · intro h
    have hinv : 0 < (b * d)⁻¹ := Rat.inv_pos.mpr hbd
    have hmul : (a * d) * (b * d)⁻¹ ≤ (c * b) * (b * d)⁻¹ := by
      have hdiff : 0 ≤ (c * b - a * d) * (b * d)⁻¹ := Rat.mul_nonneg (by grind) (by grind)
      grind
    have hinv_split : (b * d)⁻¹ = b⁻¹ * d⁻¹ := by
      have hbd0 : b * d ≠ 0 := by grind
      have h1 : (b * d) * (b⁻¹ * d⁻¹) = 1 := by
        calc (b * d) * (b⁻¹ * d⁻¹)
            = (b * b⁻¹) * (d * d⁻¹) := by grind
          _ = 1 * 1 := by rw [Rat.mul_inv_cancel b hb0, Rat.mul_inv_cancel d hd0]
          _ = 1 := by grind
      calc (b * d)⁻¹ = (b * d)⁻¹ * 1 := by grind
        _ = (b * d)⁻¹ * ((b * d) * (b⁻¹ * d⁻¹)) := by rw [h1]
        _ = ((b * d)⁻¹ * (b * d)) * (b⁻¹ * d⁻¹) := by grind
        _ = 1 * (b⁻¹ * d⁻¹) := by rw [Rat.inv_mul_cancel (b * d) hbd0]
        _ = b⁻¹ * d⁻¹ := by grind
    have hl : (a * d) * (b * d)⁻¹ = a / b := by
      rw [hinv_split, Rat.div_def]
      calc (a * d) * (b⁻¹ * d⁻¹) = (a * b⁻¹) * (d * d⁻¹) := by grind
        _ = (a * b⁻¹) * 1 := by rw [Rat.mul_inv_cancel d hd0]
        _ = a * b⁻¹ := by grind
    have hr : (c * b) * (b * d)⁻¹ = c / d := by
      rw [hinv_split, Rat.div_def]
      calc (c * b) * (b⁻¹ * d⁻¹) = (c * d⁻¹) * (b * b⁻¹) := by grind
        _ = (c * d⁻¹) * 1 := by rw [Rat.mul_inv_cancel b hb0]
        _ = c * d⁻¹ := by grind
    rw [hl, hr] at hmul
    exact hmul

private theorem rat_div_lt_div_iff {a b c d : Rat} (hb : 0 < b) (hd : 0 < d) :
    a / b < c / d ↔ a * d < c * b := by
  have h1 := rat_div_le_div_iff hd hb (a := c) (c := a)
  grind

private theorem rat_mul_div_cancel_left {a b : Rat} (ha : a ≠ 0) : a * (b / a) = b := by
  rw [Rat.div_def, Rat.mul_comm b a⁻¹, ← Rat.mul_assoc, Rat.mul_inv_cancel a ha, Rat.one_mul]

private theorem rat_div_cancel_left {k a b : Rat} (hk : k ≠ 0) (hb : b ≠ 0) :
    (k * a) / (k * b) = a / b := by
  have hkb : k * b ≠ 0 := by
    intro h
    have : k⁻¹ * (k * b) = k⁻¹ * 0 := congrArg (k⁻¹ * ·) h
    rw [← Rat.mul_assoc, Rat.inv_mul_cancel k hk, Rat.one_mul, Rat.mul_zero] at this
    exact hb this
  calc (k * a) / (k * b)
      = ((k * a) / (k * b)) * ((k * b) * (k * b)⁻¹) := by
          rw [Rat.mul_inv_cancel _ hkb, Rat.mul_one]
    _ = ((k * a) / (k * b) * (k * b)) * (k * b)⁻¹ := by grind
    _ = (k * a) * (k * b)⁻¹ := by
          rw [Rat.mul_comm ((k * a) / (k * b)), rat_mul_div_cancel_left hkb]
    _ = (a / b) * ((k * b) * (k * b)⁻¹) := by
          have h1 : (a / b) * (k * b) = k * a := by
            calc (a / b) * (k * b) = k * (b * (a / b)) := by grind
              _ = k * a := by rw [rat_mul_div_cancel_left hb]
          calc (k * a) * (k * b)⁻¹ = ((a / b) * (k * b)) * (k * b)⁻¹ := by rw [h1]
            _ = (a / b) * ((k * b) * (k * b)⁻¹) := by grind
    _ = a / b := by rw [Rat.mul_inv_cancel _ hkb, Rat.mul_one]

theorem dram_hidden_lane_cycle_ceiling_iff
    (lanes freq B_dram bpw ell k : Rat)
    (hL : 0 < lanes) (hF : 0 < freq) (hB : 0 < B_dram)
    (hb : 0 < bpw) (he : 0 < ell) (hk : 0 < k) :
    (dramReqWeightRate B_dram bpw ≤ aluWeightRate lanes freq ell ↔
      ell ≤ ellMax lanes freq B_dram bpw) ∧
    (ell ≤ ellMax lanes freq B_dram bpw →
      effBandwidth lanes freq B_dram bpw ell = B_dram) ∧
    (ellMax lanes freq B_dram bpw < ell →
      effBandwidth lanes freq B_dram bpw ell = aluBandwidth lanes freq bpw ell ∧
      effBandwidth lanes freq B_dram bpw ell < B_dram ∧
      effBandwidth lanes freq B_dram bpw ell / B_dram =
        ellMax lanes freq B_dram bpw / ell ∧
      ellMax lanes freq B_dram bpw / ell < 1) ∧
    ellMax (k * lanes) freq (k * B_dram) bpw = ellMax lanes freq B_dram bpw := by
  have _ := Rat.mul_pos hL hF
  have h8B : 0 < 8 * B_dram := by grind
  have h8e : 0 < 8 * ell := by grind
  have hB0 : B_dram ≠ 0 := by grind
  have he0 : ell ≠ 0 := by grind
  have hk0 : k ≠ 0 := by grind
  have h80 : (8 : Rat) ≠ 0 := by grind
  have h_abw_eq : aluBandwidth lanes freq bpw ell = (lanes * freq * bpw) / (8 * ell) := by
    unfold aluBandwidth aluWeightRate
    simp only [Rat.div_def]
    have hinv : (8 * ell)⁻¹ = ell⁻¹ * 8⁻¹ := by
      have h8e0 : 8 * ell ≠ 0 := by grind
      have h1 : (8 * ell) * (ell⁻¹ * 8⁻¹) = 1 := by
        calc (8 * ell) * (ell⁻¹ * 8⁻¹) = (8 * 8⁻¹) * (ell * ell⁻¹) := by grind
          _ = 1 * 1 := by rw [Rat.mul_inv_cancel 8 h80, Rat.mul_inv_cancel ell he0]
          _ = 1 := by grind
      calc (8 * ell)⁻¹ = (8 * ell)⁻¹ * 1 := by grind
        _ = (8 * ell)⁻¹ * ((8 * ell) * (ell⁻¹ * 8⁻¹)) := by rw [h1]
        _ = ((8 * ell)⁻¹ * (8 * ell)) * (ell⁻¹ * 8⁻¹) := by grind
        _ = 1 * (ell⁻¹ * 8⁻¹) := by rw [Rat.inv_mul_cancel _ h8e0]
        _ = ell⁻¹ * 8⁻¹ := by grind
    rw [hinv]; grind
  have h_le_equiv : ell ≤ ellMax lanes freq B_dram bpw ↔
      B_dram ≤ aluBandwidth lanes freq bpw ell := by
    unfold ellMax
    rw [h_abw_eq]
    have h1 : ell / 1 ≤ (lanes * freq * bpw) / (8 * B_dram) ↔
        ell * (8 * B_dram) ≤ (lanes * freq * bpw) * 1 :=
      rat_div_le_div_iff (by grind : (0 : Rat) < 1) h8B
    have h2 : B_dram / 1 ≤ (lanes * freq * bpw) / (8 * ell) ↔
        B_dram * (8 * ell) ≤ (lanes * freq * bpw) * 1 :=
      rat_div_le_div_iff (by grind : (0 : Rat) < 1) h8e
    have he1 : ell / 1 = ell := by grind
    have hB1 : B_dram / 1 = B_dram := by grind
    rw [he1] at h1
    rw [hB1] at h2
    rw [h1, h2]
    constructor <;> intro h <;> grind
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold dramReqWeightRate aluWeightRate ellMax
    rw [rat_div_le_div_iff hb he]
    have h1 : ell / 1 ≤ (lanes * freq * bpw) / (8 * B_dram) ↔
        ell * (8 * B_dram) ≤ (lanes * freq * bpw) * 1 :=
      rat_div_le_div_iff (by grind : (0 : Rat) < 1) h8B
    have he1 : ell / 1 = ell := by grind
    rw [he1] at h1
    rw [h1]
    constructor <;> intro h <;> grind
  · intro hle
    unfold effBandwidth
    have hB_le := h_le_equiv.mp hle
    simp [hB_le]
  · intro hlt
    have hnot : ¬ (B_dram ≤ aluBandwidth lanes freq bpw ell) := by
      intro hle
      have := h_le_equiv.mpr hle
      grind
    have heff : effBandwidth lanes freq B_dram bpw ell = aluBandwidth lanes freq bpw ell := by
      unfold effBandwidth; simp [hnot]
    have hratio : aluBandwidth lanes freq bpw ell / B_dram = ellMax lanes freq B_dram bpw / ell := by
      rw [h_abw_eq]; unfold ellMax
      simp only [Rat.div_def]
      have h8e0 : 8 * ell ≠ 0 := by grind
      have h8B0 : 8 * B_dram ≠ 0 := by grind
      have hinv1 : (8 * ell)⁻¹ * B_dram⁻¹ = (8 * B_dram)⁻¹ * ell⁻¹ := by
        have h1 : (8 * ell * B_dram) * ((8 * ell)⁻¹ * B_dram⁻¹) = 1 := by
          calc (8 * ell * B_dram) * ((8 * ell)⁻¹ * B_dram⁻¹)
              = ((8 * ell) * (8 * ell)⁻¹) * (B_dram * B_dram⁻¹) := by grind
            _ = 1 * 1 := by rw [Rat.mul_inv_cancel _ h8e0, Rat.mul_inv_cancel _ hB0]
            _ = 1 := by grind
        have h2 : (8 * ell * B_dram) * ((8 * B_dram)⁻¹ * ell⁻¹) = 1 := by
          calc (8 * ell * B_dram) * ((8 * B_dram)⁻¹ * ell⁻¹)
              = ((8 * B_dram) * (8 * B_dram)⁻¹) * (ell * ell⁻¹) := by grind
            _ = 1 * 1 := by rw [Rat.mul_inv_cancel _ h8B0, Rat.mul_inv_cancel _ he0]
            _ = 1 := by grind
        have hmul0 : 8 * ell * B_dram ≠ 0 := by
          intro h
          have : 0 < 8 * ell * B_dram := Rat.mul_pos h8e hB
          grind
        calc (8 * ell)⁻¹ * B_dram⁻¹
            = ((8 * ell * B_dram)⁻¹ * (8 * ell * B_dram)) * ((8 * ell)⁻¹ * B_dram⁻¹) := by
                rw [Rat.inv_mul_cancel _ hmul0, Rat.one_mul]
          _ = (8 * ell * B_dram)⁻¹ * ((8 * ell * B_dram) * ((8 * ell)⁻¹ * B_dram⁻¹)) := by grind
          _ = (8 * ell * B_dram)⁻¹ * 1 := by rw [h1]
          _ = (8 * ell * B_dram)⁻¹ * ((8 * ell * B_dram) * ((8 * B_dram)⁻¹ * ell⁻¹)) := by rw [h2]
          _ = ((8 * ell * B_dram)⁻¹ * (8 * ell * B_dram)) * ((8 * B_dram)⁻¹ * ell⁻¹) := by grind
          _ = (8 * B_dram)⁻¹ * ell⁻¹ := by rw [Rat.inv_mul_cancel _ hmul0, Rat.one_mul]
      calc (lanes * freq * bpw) * (8 * ell)⁻¹ * B_dram⁻¹
          = (lanes * freq * bpw) * ((8 * ell)⁻¹ * B_dram⁻¹) := by grind
        _ = (lanes * freq * bpw) * ((8 * B_dram)⁻¹ * ell⁻¹) := by rw [hinv1]
        _ = (lanes * freq * bpw) * (8 * B_dram)⁻¹ * ell⁻¹ := by grind
    have hlt1 : ellMax lanes freq B_dram bpw / ell < 1 := by
      have h1 : ellMax lanes freq B_dram bpw / ell < 1 / 1 ↔
          ellMax lanes freq B_dram bpw * 1 < 1 * ell :=
        rat_div_lt_div_iff he (by grind : (0 : Rat) < 1)
      have h11 : (1 : Rat) / 1 = 1 := by grind
      rw [h11] at h1
      exact h1.mpr (by grind)
    refine ⟨heff, ?_, ?_, hlt1⟩
    · rw [heff]; grind
    · rw [heff]; exact hratio
  · unfold ellMax
    have hnum : k * lanes * freq * bpw = k * (lanes * freq * bpw) := by grind
    have hden : 8 * (k * B_dram) = k * (8 * B_dram) := by grind
    rw [hnum, hden]
    exact rat_div_cancel_left hk0 (by grind)

theorem apple_silicon_m1_xort_vs_cptc_roofline_separation (k : Rat) (hk : 0 < k) :
    let lanes : Rat := 1280
    let freq : Rat := (162 : Rat) / 100
    let B_dram : Rat := 120
    let bpw : Rat := (9 : Rat) / 4
    let lmax := ellMax lanes freq B_dram bpw
    dramReqWeightRate B_dram bpw = (1280 : Rat) / 3 ∧
    lmax = (243 : Rat) / 50 ∧
    ellMax (k * lanes) freq (k * B_dram) bpw = (243 : Rat) / 50 ∧
    lmax / ((9 : Rat) / 16) = (216 : Rat) / 25 ∧
    lmax / ((3 : Rat) / 8) = (324 : Rat) / 25 ∧
    effBandwidth lanes freq B_dram bpw ((7 : Rat) / 2) = 120 ∧
    pipeBandwidth 95 bpw = (855 : Rat) / 32 ∧
    pipeBandwidth 95 bpw < 31 ∧
    4 * pipeBandwidth 95 bpw < B_dram ∧
    pipeBandwidth ((2078 : Rat) / 10) bpw = (9351 : Rat) / 160 ∧
    pipeBandwidth 246 bpw = (1107 : Rat) / 16 ∧
    pipeBandwidth 246 bpw < 105 ∧
    (173 : Rat) / 100 < dramReqWeightRate B_dram bpw / 246 ∧
    (205 : Rat) / 100 < dramReqWeightRate B_dram bpw / ((2078 : Rat) / 10) := by
  have hinv := (dram_hidden_lane_cycle_ceiling_iff 1280 ((162 : Rat) / 100) 120 ((9 : Rat) / 4) 1 k
    (by grind) (by grind) (by grind) (by grind) (by grind) hk).2.2.2
  have hlmax : ellMax 1280 ((162 : Rat) / 100) 120 ((9 : Rat) / 4) = (243 : Rat) / 50 := by
    unfold ellMax; grind
  refine ⟨by unfold dramReqWeightRate; grind, hlmax, ?_,
    by rw [hlmax]; grind,
    by rw [hlmax]; grind,
    by unfold effBandwidth aluBandwidth aluWeightRate; grind,
    by unfold pipeBandwidth; grind,
    by unfold pipeBandwidth; grind,
    by unfold pipeBandwidth; grind,
    by unfold pipeBandwidth; grind,
    by unfold pipeBandwidth; grind,
    by unfold pipeBandwidth; grind,
    by unfold dramReqWeightRate; grind,
    by unfold dramReqWeightRate; grind⟩
  rw [hinv, hlmax]

theorem nvidia_high_lc_regime_negctrl :
    let lanes : Rat := 16384
    let freq : Rat := (5 : Rat) / 2
    let B_dram : Rat := 810
    let bpw : Rat := (9 : Rat) / 4
    ellMax lanes freq B_dram bpw = (128 : Rat) / 9 ∧
    (10 : Rat) ≤ ellMax lanes freq B_dram bpw ∧
    effBandwidth lanes freq B_dram bpw 10 = 810 := by
  refine ⟨by unfold ellMax; grind,
    by unfold ellMax; grind,
    by unfold effBandwidth aluBandwidth aluWeightRate; grind⟩

/-! ## Part 3 Proofs: Two-Level `FP16 + UFP8_E4M4` Scale Overhead & Relative Error -/

theorem two_level_ufp8_scale_overhead_exact
    (g K : Rat) (hg : 0 < g) (hK : 0 < K) :
    scaleOverhead1 16 g - scaleOverhead2 16 8 g K = 8 / g - 16 / K ∧
    (0 < scaleOverhead1 16 g - scaleOverhead2 16 8 g K ↔ 2 * g < K) ∧
    scaleOverhead1 16 64 - scaleOverhead1 8 64 = (1 : Rat) / 8 ∧
    (2048 ≤ K →
      (15 : Rat) / 128 ≤ scaleOverhead1 16 64 - scaleOverhead2 16 8 64 K ∧
      scaleOverhead1 16 64 - scaleOverhead2 16 8 64 K < (1 : Rat) / 8) ∧
    scaleOverhead1 16 64 - scaleOverhead2 16 8 64 2560 = (19 : Rat) / 160 ∧
    scaleOverhead1 16 64 - scaleOverhead2 16 8 64 2880 = (43 : Rat) / 360 ∧
    scaleOverhead1 16 64 - scaleOverhead2 16 8 64 128 = 0 ∧
    scaleOverhead1 16 64 - scaleOverhead2 16 8 64 64 < 0 := by
  have hdiff : scaleOverhead1 16 g - scaleOverhead2 16 8 g K = 8 / g - 16 / K := by
    unfold scaleOverhead1 scaleOverhead2
    simp only [Rat.div_def]
    grind
  refine ⟨hdiff, ?_,
    by unfold scaleOverhead1; grind,
    ?_,
    by unfold scaleOverhead1 scaleOverhead2; grind,
    by unfold scaleOverhead1 scaleOverhead2; grind,
    by unfold scaleOverhead1 scaleOverhead2; grind,
    by unfold scaleOverhead1 scaleOverhead2; grind⟩
  · rw [hdiff]
    have hlt := rat_div_lt_div_iff hK hg (a := 16) (c := 8)
    constructor <;> intro h
    · have : 16 / K < 8 / g := by grind
      have hmul := hlt.mp this
      grind
    · have hmul : 16 * g < 8 * K := by grind
      have := hlt.mpr hmul
      grind
  · intro hK2048
    have h64 : scaleOverhead1 16 64 - scaleOverhead2 16 8 64 K = (1 : Rat) / 8 - 16 / K := by
      unfold scaleOverhead1 scaleOverhead2
      have h1 : (16 : Rat) / 64 - (8 : Rat) / 64 = (1 : Rat) / 8 := by grind
      grind
    rw [h64]
    have hpos : 0 < 16 / K := by
      have h1 := rat_div_lt_div_iff (by grind : (0 : Rat) < 1) hK (a := 0) (c := 16)
      have h0 : (0 : Rat) / 1 = 0 := by grind
      rw [h0] at h1
      exact h1.mpr (by grind)
    have hle : 16 / K ≤ (1 : Rat) / 128 := by
      have h1 := rat_div_le_div_iff hK (by grind : (0 : Rat) < 128) (a := 16) (c := 1)
      exact h1.mpr (by grind)
    constructor <;> grind

theorem ufp8_e4m4_vs_e8m0_relative_error_separation
    (m : Nat) (x : Rat)
    (hlo : ufp8Grid m ≤ x) (hhi : x ≤ ufp8Grid (m + 1)) :
    (∃ q : Rat, (q = ufp8Grid m ∨ q = ufp8Grid (m + 1)) ∧
      rabs (x - q) / x ≤ (1 : Rat) / 32) ∧
    rabs ((3 : Rat) / 2 - 1) / ((3 : Rat) / 2) = (1 : Rat) / 3 ∧
    rabs ((3 : Rat) / 2 - 2) / ((3 : Rat) / 2) = (1 : Rat) / 3 ∧
    ((1 : Rat) / 3) / ((1 : Rat) / 32) = (32 : Rat) / 3 := by
  have hm_ge1 : (1 : Rat) ≤ ufp8Grid m := by
    unfold ufp8Grid
    have h1 : (1 : Rat) / 1 ≤ ((16 + m : Nat) : Rat) / 16 ↔
        (1 : Rat) * 16 ≤ ((16 + m : Nat) : Rat) * 1 :=
      rat_div_le_div_iff (by grind : (0 : Rat) < 1) (by grind : (0 : Rat) < 16)
    have h11 : (1 : Rat) / 1 = 1 := by grind
    rw [h11] at h1
    apply h1.mpr
    have hnat : 16 ≤ 16 + m := by omega
    have hrat : ((16 : Nat) : Rat) ≤ ((16 + m : Nat) : Rat) := by
      exact Rat.natCast_le_natCast.mpr hnat
    grind
  have hx1 : (1 : Rat) ≤ x := by grind
  have hxpos : 0 < x := by grind
  have hstep : (ufp8Grid (m + 1) - ufp8Grid m) * 32 = 2 := by
    unfold ufp8Grid
    have hcast : ((16 + (m + 1) : Nat) : Rat) = ((16 + m : Nat) : Rat) + 1 := by
      have : 16 + (m + 1) = (16 + m) + 1 := by omega
      rw [this, Rat.natCast_add]
      simp
    rw [hcast]
    simp only [Rat.div_def]
    grind
  refine ⟨?_, by unfold rabs; grind, by unfold rabs; grind, by grind⟩
  by_cases hmid : (x - ufp8Grid m) * 32 ≤ 1
  · refine ⟨ufp8Grid m, Or.inl rfl, ?_⟩
    have habs : rabs (x - ufp8Grid m) = x - ufp8Grid m := by
      unfold rabs; have : 0 ≤ x - ufp8Grid m := by grind
      simp [this]
    rw [habs]
    have h1 := rat_div_le_div_iff hxpos (by grind : (0 : Rat) < 32) (a := x - ufp8Grid m) (c := 1)
    exact h1.mpr (by grind)
  · refine ⟨ufp8Grid (m + 1), Or.inr rfl, ?_⟩
    have habs : rabs (x - ufp8Grid (m + 1)) = ufp8Grid (m + 1) - x := by
      unfold rabs
      by_cases h0 : 0 ≤ x - ufp8Grid (m + 1)
      · grind
      · simp [h0]; grind
    rw [habs]
    have h1 := rat_div_le_div_iff hxpos (by grind : (0 : Rat) < 32)
      (a := ufp8Grid (m + 1) - x) (c := 1)
    exact h1.mpr (by grind)

end XORTrellis
