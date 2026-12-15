import StealPivotsDefs

/-!
# StealPivotsProofs
Complete Pure-`Init` Lean 4.36.0 proofs matching every frozen signature in `StealPivotsSpec.lean`
declaration-for-declaration (`fs-eb77`).

ZERO Mathlib, ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO `Lean.ofReduceBool`.
Axioms strictly within `[propext, Classical.choice, Quot.sound]`.
-/

namespace StealPivots

/-! ## Section 0: Pure-`Init` Rational, Vector, & Finite-Sum Helpers -/

private theorem rat_sq_nonneg (x : Rat) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Rat.mul_nonneg hx hx
  · have hnx : 0 ≤ -x := by grind
    have hmul : 0 ≤ (-x) * (-x) := Rat.mul_nonneg hnx hnx
    have heq : (-x) * (-x) = x * x := by grind
    rw [← heq]; exact hmul

private theorem rat_mul_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b :=
  Rat.mul_pos ha hb

private theorem rat_div_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [Rat.div_def]
  exact Rat.mul_pos ha (Rat.inv_pos.mpr hb)

private theorem rat_div_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  rw [Rat.div_def]
  exact Rat.mul_nonneg ha (Rat.le_of_lt (Rat.inv_pos.mpr hb))

private theorem rat_natCast_le {a b : Nat} (h : a ≤ b) : (a : Rat) ≤ (b : Rat) :=
  Rat.natCast_le_natCast.mpr h

private theorem rat_natCast_lt {a b : Nat} (h : a < b) : (a : Rat) < (b : Rat) :=
  Rat.natCast_lt_natCast.mpr h

private theorem rat_lt_div_iff {a b c : Rat} (hc : 0 < c) : a < b / c ↔ a * c < b := by
  have hcne : c ≠ 0 := by grind
  have hcancel : (b / c) * c = b := Rat.div_mul_cancel hcne
  constructor
  · intro h
    have hpos : 0 < (b / c - a) * c := rat_mul_pos (by grind) hc
    grind
  · intro h
    have hpos : 0 < (b - a * c) / c := rat_div_pos (by grind) hc
    have hmul : ((b - a * c) / c) * c = b - a * c := Rat.div_mul_cancel hcne
    have hdiff : b / c - a = (b - a * c) / c := by
      have heq : (b / c - a) * c = ((b - a * c) / c) * c := by grind
      grind
    grind

private theorem rat_div_lt_iff {a b c : Rat} (hc : 0 < c) : a / c < b ↔ a < b * c := by
  have hcne : c ≠ 0 := by grind
  have hcancel : (a / c) * c = a := Rat.div_mul_cancel hcne
  constructor
  · intro h
    have hpos : 0 < (b - a / c) * c := rat_mul_pos (by grind) hc
    grind
  · intro h
    have hpos : 0 < (b * c - a) / c := rat_div_pos (by grind) hc
    have hmul : ((b * c - a) / c) * c = b * c - a := Rat.div_mul_cancel hcne
    have hdiff : b - a / c = (b * c - a) / c := by
      have heq : (b - a / c) * c = ((b * c - a) / c) * c := by grind
      grind
    grind

private theorem rat_le_div_iff {a b c : Rat} (hc : 0 < c) : a ≤ b / c ↔ a * c ≤ b := by
  constructor
  · intro h
    by_cases hlt : b < a * c
    · have : b / c < a := (rat_div_lt_iff hc).mpr hlt
      grind
    · grind
  · intro h
    by_cases hlt : b / c < a
    · have : b < a * c := (rat_div_lt_iff hc).mp hlt
      grind
    · grind

private theorem rat_div_le_iff {a b c : Rat} (hc : 0 < c) : a / c ≤ b ↔ a ≤ b * c := by
  constructor
  · intro h
    by_cases hlt : b * c < a
    · have : b < a / c := (rat_lt_div_iff hc).mpr hlt
      grind
    · grind
  · intro h
    by_cases hlt : b < a / c
    · have : b * c < a := (rat_lt_div_iff hc).mp hlt
      grind
    · grind

private theorem rat_div_eq_iff {a b c : Rat} (hc : c ≠ 0) : a / c = b ↔ a = b * c := by
  have hcancel : (a / c) * c = a := Rat.div_mul_cancel hc
  constructor
  · intro h; rw [← h]; exact hcancel.symm
  · intro h
    have h1 : (a / c) * c = b * c := by rw [hcancel, h]
    grind

private theorem rabs_nonneg (x : Rat) : 0 ≤ rabs x := by
  unfold rabs; split <;> grind

private theorem rabs_zero : rabs 0 = 0 := by
  unfold rabs; simp

private theorem rabs_neg (x : Rat) : rabs (-x) = rabs x := by
  unfold rabs; split <;> split <;> grind

private theorem rabs_add_le (a b : Rat) : rabs (a + b) ≤ rabs a + rabs b := by
  unfold rabs; split <;> split <;> split <;> grind

private theorem rabs_mul (a b : Rat) : rabs (a * b) = rabs a * rabs b := by
  unfold rabs
  by_cases ha : 0 ≤ a <;> by_cases hb : 0 ≤ b
  · have hab : 0 ≤ a * b := Rat.mul_nonneg ha hb
    simp [ha, hb, hab]
  · have hnb : 0 ≤ -b := by grind
    have hprod : 0 ≤ a * (-b) := Rat.mul_nonneg ha hnb
    have hab : a * b ≤ 0 := by grind
    by_cases h0 : a * b = 0
    · simp [ha, hb, h0]; grind
    · have hnot : ¬ (0 ≤ a * b) := by grind
      simp [ha, hb, hnot]; grind
  · have hna : 0 ≤ -a := by grind
    have hprod : 0 ≤ (-a) * b := Rat.mul_nonneg hna hb
    have hab : a * b ≤ 0 := by grind
    by_cases h0 : a * b = 0
    · simp [ha, hb, h0]; grind
    · have hnot : ¬ (0 ≤ a * b) := by grind
      simp [ha, hb, hnot]; grind
  · have hna : 0 ≤ -a := by grind
    have hnb : 0 ≤ -b := by grind
    have hprod : 0 ≤ (-a) * (-b) := Rat.mul_nonneg hna hnb
    have hab : 0 ≤ a * b := by grind
    simp [ha, hb, hab]; grind

private theorem rabs_mul_le {a b M : Rat} (ha : rabs a ≤ M) :
    rabs (a * b) ≤ M * rabs b := by
  rw [rabs_mul]
  have hb : 0 ≤ rabs b := rabs_nonneg b
  have hd : 0 ≤ M - rabs a := by grind
  have hm : 0 ≤ (M - rabs a) * rabs b := Rat.mul_nonneg hd hb
  grind

private theorem vdot_comm : ∀ (x y : List Rat), vdot x y = vdot y x
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | x :: xs, y :: ys => by
      simp only [vdot, vdot_comm xs ys]; grind

private theorem vdot_vscale_left (c : Rat) :
    ∀ (x y : List Rat), vdot (vscale c x) y = c * vdot x y
  | [], [] => by simp [vscale, vdot]
  | [], _ :: _ => by simp [vscale, vdot]
  | _ :: _, [] => by simp [vscale, vdot]
  | x :: xs, y :: ys => by
      simp only [vscale, vdot, vdot_vscale_left c xs ys]; grind

private theorem vdot_vscale_right (c : Rat) (x y : List Rat) :
    vdot x (vscale c y) = c * vdot x y := by
  rw [vdot_comm, vdot_vscale_left, vdot_comm]

private theorem vdot_vadd_left :
    ∀ (x y z : List Rat), x.length = y.length →
      vdot (vadd x y) z = vdot x z + vdot y z
  | [], [], _, _ => by simp [vadd, vdot]; grind
  | _ :: _, [], _, h => by simp at h
  | [], _ :: _, _, h => by simp at h
  | x :: xs, y :: ys, [], _ => by simp [vadd, vdot]; grind
  | x :: xs, y :: ys, z :: zs, h => by
      simp only [List.length_cons, Nat.add_right_cancel_iff] at h
      simp only [vadd, vdot, vdot_vadd_left xs ys zs h]; grind

private theorem vdot_vadd_right (x y z : List Rat) (h : y.length = z.length) :
    vdot x (vadd y z) = vdot x y + vdot x z := by
  rw [vdot_comm, vdot_vadd_left y z x h, vdot_comm y x, vdot_comm z x]

private theorem vdot_vsub_left :
    ∀ (x y z : List Rat), x.length = y.length →
      vdot (vsub x y) z = vdot x z - vdot y z
  | [], [], _, _ => by simp [vsub, vdot]; grind
  | _ :: _, [], _, h => by simp at h
  | [], _ :: _, _, h => by simp at h
  | x :: xs, y :: ys, [], _ => by simp [vsub, vdot]; grind
  | x :: xs, y :: ys, z :: zs, h => by
      simp only [List.length_cons, Nat.add_right_cancel_iff] at h
      simp only [vsub, vdot, vdot_vsub_left xs ys zs h]; grind

private theorem vdot_vsub_right (x y z : List Rat) (h : y.length = z.length) :
    vdot x (vsub y z) = vdot x y - vdot x z := by
  rw [vdot_comm, vdot_vsub_left y z x h, vdot_comm y x, vdot_comm z x]

private theorem vscale_length (c : Rat) : ∀ (x : List Rat), (vscale c x).length = x.length
  | [] => rfl
  | _ :: xs => by simp [vscale, vscale_length c xs]

private theorem vadd_length : ∀ (x y : List Rat), x.length = y.length → (vadd x y).length = x.length
  | [], [], _ => rfl
  | _ :: _, [], h => by simp at h
  | [], _ :: _, h => by simp at h
  | _ :: xs, _ :: ys, h => by
      simp only [List.length_cons, Nat.add_right_cancel_iff] at h
      simp [vadd, vadd_length xs ys h]

private theorem vsub_length : ∀ (x y : List Rat), x.length = y.length → (vsub x y).length = x.length
  | [], [], _ => rfl
  | _ :: _, [], h => by simp at h
  | [], _ :: _, h => by simp at h
  | _ :: xs, _ :: ys, h => by
      simp only [List.length_cons, Nat.add_right_cancel_iff] at h
      simp [vsub, vsub_length xs ys h]

private theorem vnorm2_vscale (c : Rat) (x : List Rat) :
    vnorm2 (vscale c x) = c * c * vnorm2 x := by
  unfold vnorm2
  rw [vdot_vscale_left, vdot_vscale_right]
  grind

private theorem vnorm2_vadd (x y : List Rat) (h : x.length = y.length) :
    vnorm2 (vadd x y) = vnorm2 x + 2 * vdot x y + vnorm2 y := by
  unfold vnorm2
  rw [vdot_vadd_left x y (vadd x y) h, vdot_vadd_right x x y h, vdot_vadd_right y x y h, vdot_comm y x]
  grind

private theorem vnorm2_vsub (x y : List Rat) (h : x.length = y.length) :
    vnorm2 (vsub x y) = vnorm2 x - 2 * vdot x y + vnorm2 y := by
  unfold vnorm2
  rw [vdot_vsub_left x y (vsub x y) h, vdot_vsub_right x x y h, vdot_vsub_right y x y h, vdot_comm y x]
  grind

private theorem vnorm2_append : ∀ (xs ys : List Rat), vnorm2 (xs ++ ys) = vnorm2 xs + vnorm2 ys
  | [], ys => by simp [vnorm2, vdot]; grind
  | x :: xs, ys => by
      simp only [List.cons_append, vnorm2, vdot]
      have ih := vnorm2_append xs ys
      unfold vnorm2 at ih
      grind

private theorem vsum4_append : ∀ (xs ys : List Rat), vsum4 (xs ++ ys) = vsum4 xs + vsum4 ys
  | [], ys => by simp [vsum4]; grind
  | x :: xs, ys => by
      simp only [List.cons_append, vsum4, vsum4_append xs ys]; grind

private theorem vsuppCount_append : ∀ (xs ys : List Rat),
    vsuppCount (xs ++ ys) = vsuppCount xs + vsuppCount ys
  | [], ys => by simp [vsuppCount]
  | x :: xs, ys => by
      simp only [List.cons_append, vsuppCount, vsuppCount_append xs ys]; omega

private theorem sumRange_congr {f g : Nat → Rat} {n : Nat}
    (h : ∀ i, i < n → f i = g i) : sumRange f n = sumRange g n := by
  induction n with
  | zero => rfl
  | succ k ih =>
      simp only [sumRange]
      rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

private theorem sumRange_const (c : Rat) (n : Nat) :
    sumRange (fun _ => c) n = (n : Rat) * c := by
  induction n with
  | zero => simp [sumRange]
  | succ k ih =>
      simp only [sumRange, ih]
      have hcast : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := by simp [Rat.natCast_add]
      rw [hcast]; grind

private theorem sumRange_add (f g : Nat → Rat) (n : Nat) :
    sumRange (fun i => f i + g i) n = sumRange f n + sumRange g n := by
  induction n with
  | zero => simp [sumRange]; grind
  | succ k ih => simp only [sumRange, ih]; grind

private theorem sumRange_mul_left (c : Rat) (f : Nat → Rat) (n : Nat) :
    sumRange (fun i => c * f i) n = c * sumRange f n := by
  induction n with
  | zero => simp [sumRange]
  | succ k ih => simp only [sumRange, ih]; grind

private theorem sumRange_mul_right (f : Nat → Rat) (c : Rat) (n : Nat) :
    sumRange (fun i => f i * c) n = sumRange f n * c := by
  induction n with
  | zero => simp [sumRange]
  | succ k ih => simp only [sumRange, ih]; grind

private theorem sumRange_nonneg {f : Nat → Rat} {n : Nat}
    (h : ∀ i, i < n → 0 ≤ f i) : 0 ≤ sumRange f n := by
  induction n with
  | zero => simp [sumRange]
  | succ k ih =>
      simp only [sumRange]
      have h1 := ih (fun i hi => h i (Nat.lt_succ_of_lt hi))
      have h2 := h k (Nat.lt_succ_self k)
      grind

private theorem sumRange_le {f g : Nat → Rat} {n : Nat}
    (h : ∀ i, i < n → f i ≤ g i) : sumRange f n ≤ sumRange g n := by
  induction n with
  | zero => simp [sumRange]
  | succ k ih =>
      simp only [sumRange]
      have h1 := ih (fun i hi => h i (Nat.lt_succ_of_lt hi))
      have h2 := h k (Nat.lt_succ_self k)
      grind

private theorem sumRange_swap (f : Nat → Nat → Rat) (m n : Nat) :
    sumRange (fun i => sumRange (fun j => f i j) n) m =
      sumRange (fun j => sumRange (fun i => f i j) m) n := by
  induction m with
  | zero =>
      simp only [sumRange]
      have h0 : sumRange (fun _ => (0 : Rat)) n = 0 := by
        rw [sumRange_const]; simp
      exact h0.symm
  | succ k ih =>
      simp only [sumRange, ih]
      rw [← sumRange_add]

private theorem sumFin_congr {n : Nat} {f g : Fin n → Rat}
    (h : ∀ i : Fin n, f i = g i) : sumFin f = sumFin g := by
  unfold sumFin
  apply sumRange_congr
  intro i hi; simp [hi, h ⟨i, hi⟩]

private theorem sumFin_const {n : Nat} (c : Rat) :
    sumFin (fun _ : Fin n => c) = (n : Rat) * c := by
  unfold sumFin
  have h : sumRange (fun i => if _ : i < n then c else 0) n = sumRange (fun _ => c) n := by
    apply sumRange_congr; intro i hi; simp [hi]
  rw [h, sumRange_const]

private theorem sumFin_add {n : Nat} (f g : Fin n → Rat) :
    sumFin (fun i => f i + g i) = sumFin f + sumFin g := by
  unfold sumFin
  have h : sumRange (fun i => if h : i < n then f ⟨i, h⟩ + g ⟨i, h⟩ else 0) n =
      sumRange (fun i => (if h : i < n then f ⟨i, h⟩ else 0) + (if h : i < n then g ⟨i, h⟩ else 0)) n := by
    apply sumRange_congr; intro i hi; simp [hi]
  rw [h, sumRange_add]

private theorem sumFin_mul_left {n : Nat} (c : Rat) (f : Fin n → Rat) :
    sumFin (fun i => c * f i) = c * sumFin f := by
  unfold sumFin
  have h : sumRange (fun i => if h : i < n then c * f ⟨i, h⟩ else 0) n =
      sumRange (fun i => c * (if h : i < n then f ⟨i, h⟩ else 0)) n := by
    apply sumRange_congr; intro i hi; simp [hi]
  rw [h, sumRange_mul_left]

private theorem sumFin_mul_right {n : Nat} (f : Fin n → Rat) (c : Rat) :
    sumFin (fun i => f i * c) = sumFin f * c := by
  unfold sumFin
  have h : sumRange (fun i => if h : i < n then f ⟨i, h⟩ * c else 0) n =
      sumRange (fun i => (if h : i < n then f ⟨i, h⟩ else 0) * c) n := by
    apply sumRange_congr; intro i hi; simp [hi]
  rw [h, sumRange_mul_right]

private theorem sumFin_le {n : Nat} {f g : Fin n → Rat}
    (h : ∀ i : Fin n, f i ≤ g i) : sumFin f ≤ sumFin g := by
  unfold sumFin
  apply sumRange_le
  intro i hi; simp [hi, h ⟨i, hi⟩]

private theorem sumFin_nonneg {n : Nat} {f : Fin n → Rat}
    (h : ∀ i : Fin n, 0 ≤ f i) : 0 ≤ sumFin f := by
  unfold sumFin
  apply sumRange_nonneg
  intro i hi; simp [hi, h ⟨i, hi⟩]

private theorem sumFin_swap {m n : Nat} (f : Fin m → Fin n → Rat) :
    sumFin (fun i => sumFin (fun j => f i j)) =
      sumFin (fun j => sumFin (fun i => f i j)) := by
  unfold sumFin
  have hL :
      sumRange (fun i => if hi : i < m then
          sumRange (fun j => if hj : j < n then f ⟨i, hi⟩ ⟨j, hj⟩ else 0) n
        else 0) m =
      sumRange (fun i => sumRange (fun j =>
        if hi : i < m then if hj : j < n then f ⟨i, hi⟩ ⟨j, hj⟩ else 0 else 0) n) m := by
    apply sumRange_congr; intro i hi; simp [hi]
  have hR :
      sumRange (fun j => if hj : j < n then
          sumRange (fun i => if hi : i < m then f ⟨i, hi⟩ ⟨j, hj⟩ else 0) m
        else 0) n =
      sumRange (fun j => sumRange (fun i =>
        if hi : i < m then if hj : j < n then f ⟨i, hi⟩ ⟨j, hj⟩ else 0 else 0) m) n := by
    apply sumRange_congr; intro j hj
    simp only [hj, dite_true]
  rw [hL, hR, sumRange_swap]

/-! ## Section 1: Family 1 Proofs (`TurboQuant Q3_LM + 1b QJL` vs 0-Bit `gamma_K*`) -/

theorem thm1a_lloyd_max_orth_decomposition_and_unbiased_gamma
    (k k_hat : List Rat) (D : Rat)
    (hlen : k.length = k_hat.length)
    (hk : vnorm2 k = 1)
    (horth : vdot k_hat (vsub k k_hat) = 0)
    (hD : vnorm2 (vsub k k_hat) = D)
    (hD1 : D < 1) :
    let e_perp := vsub k_hat (vscale (1 - D) k)
    let k_deb := vscale (gammaKStar D) k_hat
    vnorm2 k_hat = 1 - D ∧
    vdot k k_hat = 1 - D ∧
    vdot k e_perp = 0 ∧
    vnorm2 e_perp = D * (1 - D) ∧
    vdot k k_deb = 1 ∧
    vnorm2 (vsub k_deb k) = D / (1 - D) := by
  have h1mD_pos : 0 < 1 - D := by grind
  have h1mD_ne : 1 - D ≠ 0 := by grind
  have hdot_eq : vdot k k_hat = vnorm2 k_hat := by
    rw [vdot_vsub_right k_hat k k_hat hlen, vdot_comm k_hat k] at horth
    unfold vnorm2; grind
  have hnorm_sub : vnorm2 (vsub k k_hat) = vnorm2 k - 2 * vdot k k_hat + vnorm2 k_hat :=
    vnorm2_vsub k k_hat hlen
  have hnorm_kh : vnorm2 k_hat = 1 - D := by
    rw [hD, hk, hdot_eq] at hnorm_sub; grind
  have hdot_kh : vdot k k_hat = 1 - D := by rw [hdot_eq, hnorm_kh]
  have hlen_sc : k_hat.length = (vscale (1 - D) k).length := by
    rw [vscale_length, hlen]
  have hlen_deb : (vscale (gammaKStar D) k_hat).length = k.length := by
    rw [vscale_length, hlen]
  refine ⟨hnorm_kh, hdot_kh, ?_, ?_, ?_, ?_⟩
  · rw [vdot_vsub_right k k_hat (vscale (1 - D) k) hlen_sc, vdot_vscale_right]
    change vdot k k_hat - (1 - D) * vnorm2 k = 0
    rw [hdot_kh, hk]; grind
  · rw [vnorm2_vsub k_hat (vscale (1 - D) k) hlen_sc, vdot_vscale_right, vnorm2_vscale,
        vdot_comm k_hat k, hdot_kh, hnorm_kh, hk]
    grind
  · rw [vdot_vscale_right, hdot_kh]
    unfold gammaKStar
    have hmul : (1 / (1 - D)) * (1 - D) = 1 := Rat.div_mul_cancel h1mD_ne
    exact hmul
  · rw [vnorm2_vsub (vscale (gammaKStar D) k_hat) k hlen_deb, vnorm2_vscale,
        vdot_vscale_left, vdot_comm k_hat k, hdot_kh, hnorm_kh, hk]
    unfold gammaKStar
    have hmul : (1 / (1 - D)) * (1 - D) = 1 := Rat.div_mul_cancel h1mD_ne
    have hinv : (1 / (1 - D)) * (1 / (1 - D)) * (1 - D) = 1 / (1 - D) := by
      have : (1 / (1 - D)) * ((1 / (1 - D)) * (1 - D)) = 1 / (1 - D) := by rw [hmul]; grind
      grind
    rw [hinv, hmul]
    symm
    apply (rat_div_eq_iff h1mD_ne).mpr
    have hsub : (1 / (1 - D) - 1) * (1 - D) = 1 - (1 - D) := by grind
    grind

theorem thm1b_qjl_vs_gammaK_distractor_variance_crossover
    (d : Nat) (D sig2 c_qjl : Rat)
    (hd : 2 ≤ d) (hD0 : 0 < D) (hD1 : D < 1)
    (hsig0 : 0 ≤ sig2) (hsig1 : sig2 ≤ D * (1 - D)) :
    0 ≤ varGammaStar0 d D sig2 ∧
    (varGammaStar0 d D sig2 < varTQ0 d D sig2 c_qjl ↔
      ((d : Rat) + ((1 - D) * (1 - D))) * (D * (1 - D) - sig2) <
        ((1 - D) * (1 - D)) * (((d : Rat) - 1) * (c_qjl * D))) ∧
    (0 < sig2 →
      varGammaStar0 d D sig2 < varGammaStar0 d D 0 ∧
      varTQ0 d D 0 c_qjl < varTQ0 d D sig2 c_qjl) ∧
    (64 ≤ d → D ≤ (3 : Rat) / 10 → (223 : Rat) / 142 ≤ c_qjl →
      varGammaStar0 d D sig2 < varTQ0 d D sig2 c_qjl) := by
  have hd_pos : (0 : Rat) < (d : Rat) := by
    have : (2 : Rat) ≤ (d : Rat) := rat_natCast_le hd
    grind
  have hdm1_pos : (0 : Rat) < (d : Rat) - 1 := by
    have : (2 : Rat) ≤ (d : Rat) := rat_natCast_le hd
    grind
  have h1mD_pos : 0 < 1 - D := by grind
  have h1mD2_pos : 0 < (1 - D) * (1 - D) := rat_mul_pos h1mD_pos h1mD_pos
  have hden_pos : 0 < ((1 - D) * (1 - D)) * ((d : Rat) - 1) := rat_mul_pos h1mD2_pos hdm1_pos
  have hiff : varGammaStar0 d D sig2 < varTQ0 d D sig2 c_qjl ↔
      ((d : Rat) + ((1 - D) * (1 - D))) * (D * (1 - D) - sig2) <
        ((1 - D) * (1 - D)) * (((d : Rat) - 1) * (c_qjl * D)) := by
    unfold varGammaStar0 varTQ0 varBare0
    rw [rat_lt_div_iff hd_pos]
    have hmul_eq : (D * (1 - D) - sig2) / (((1 - D) * (1 - D)) * ((d : Rat) - 1)) * (d : Rat) =
        ((d : Rat) * (D * (1 - D) - sig2)) / (((1 - D) * (1 - D)) * ((d : Rat) - 1)) := by
      have hne : ((1 - D) * (1 - D)) * ((d : Rat) - 1) ≠ 0 := by grind
      have h1 := Rat.div_mul_cancel (a := D * (1 - D) - sig2) hne
      symm
      apply (rat_div_eq_iff hne).mpr
      have h2 : (D * (1 - D) - sig2) / (((1 - D) * (1 - D)) * ((d : Rat) - 1)) *
          (((1 - D) * (1 - D)) * ((d : Rat) - 1)) = D * (1 - D) - sig2 := h1
      grind
    have hrhs_eq : c_qjl * D - (D * (1 - D) - sig2) / ((d : Rat) - 1) =
        (((d : Rat) - 1) * (c_qjl * D) - (D * (1 - D) - sig2)) / ((d : Rat) - 1) := by
      have hne : (d : Rat) - 1 ≠ 0 := by grind
      have h1 := Rat.div_mul_cancel (a := D * (1 - D) - sig2) hne
      symm
      exact (rat_div_eq_iff hne).mpr (by grind)
    rw [hmul_eq, hrhs_eq, rat_div_lt_iff hden_pos]
    have hne : (d : Rat) - 1 ≠ 0 := by grind
    have hsimp : (((d : Rat) - 1) * (c_qjl * D) - (D * (1 - D) - sig2)) / ((d : Rat) - 1) *
        (((1 - D) * (1 - D)) * ((d : Rat) - 1)) =
        ((1 - D) * (1 - D)) * (((d : Rat) - 1) * (c_qjl * D) - (D * (1 - D) - sig2)) := by
      have h1 := Rat.div_mul_cancel
        (a := ((d : Rat) - 1) * (c_qjl * D) - (D * (1 - D) - sig2)) hne
      grind
    rw [hsimp]
    grind
  have hvar_nn : 0 ≤ varGammaStar0 d D sig2 := by
    unfold varGammaStar0
    exact rat_div_nonneg (by grind) hden_pos
  refine ⟨hvar_nn, hiff, ?_, ?_⟩
  · intro hsig_pos
    constructor
    · unfold varGammaStar0
      rw [rat_div_lt_iff hden_pos]
      have hne : ((1 - D) * (1 - D)) * ((d : Rat) - 1) ≠ 0 := by grind
      rw [Rat.div_mul_cancel hne]; grind
    · unfold varTQ0 varBare0
      rw [rat_div_lt_iff hd_pos, Rat.div_mul_cancel (by grind : (d : Rat) ≠ 0)]
      have hsub : (D * (1 - D) - sig2) / ((d : Rat) - 1) < (D * (1 - D) - 0) / ((d : Rat) - 1) := by
        rw [rat_div_lt_iff hdm1_pos, Rat.div_mul_cancel (by grind : (d : Rat) - 1 ≠ 0)]
        grind
      grind
  · intro hd64 hD310 hc223
    rw [hiff]
    have hd_rat : (64 : Rat) ≤ (d : Rat) := rat_natCast_le hd64
    have h1mD_lo : (7 : Rat) / 10 ≤ 1 - D := by grind
    have hterm_le : D * (1 - D) - sig2 ≤ D * (1 - D) := by grind
    have hcoef_pos : 0 < (d : Rat) + (1 - D) * (1 - D) := by grind
    have hlhs_le : ((d : Rat) + (1 - D) * (1 - D)) * (D * (1 - D) - sig2) ≤
        ((d : Rat) + (1 - D) * (1 - D)) * (D * (1 - D)) := by
      have := Rat.mul_nonneg (by grind : 0 ≤ (d : Rat) + (1 - D) * (1 - D)) hsig0
      grind
    have h1mD_c_lo : (1561 : Rat) / 1420 ≤ (1 - D) * c_qjl := by
      have h1 : 0 ≤ (1 - D - (7 : Rat) / 10) * c_qjl := Rat.mul_nonneg (by grind) (by grind)
      have h2 : 0 ≤ ((7 : Rat) / 10) * (c_qjl - (223 : Rat) / 142) :=
        Rat.mul_nonneg (by grind) (by grind)
      grind
    have hrhs_ge : (1561 : Rat) / 1420 * ((d : Rat) - 1) ≤ ((1 - D) * c_qjl) * ((d : Rat) - 1) := by
      have := Rat.mul_nonneg (by grind : 0 ≤ (1 - D) * c_qjl - (1561 : Rat) / 1420) (by grind : 0 ≤ (d : Rat) - 1)
      grind
    have hsq_lt1 : (1 - D) * (1 - D) < 1 := by
      have := rat_mul_pos h1mD_pos (by grind : 0 < D)
      have := rat_mul_pos (by grind : 0 < 1 - D) (by grind : 0 < 1 - (1 - D))
      grind
    have hstrict_scalar : (d : Rat) + (1 - D) * (1 - D) < (1 - D) * (((d : Rat) - 1) * c_qjl) := by
      grind
    have hD1mD_pos : 0 < D * (1 - D) := rat_mul_pos hD0 h1mD_pos
    have hfinal : ((d : Rat) + (1 - D) * (1 - D)) * (D * (1 - D)) <
        ((1 - D) * (((d : Rat) - 1) * c_qjl)) * (D * (1 - D)) := by
      have := rat_mul_pos (by grind : 0 < (1 - D) * (((d : Rat) - 1) * c_qjl) - ((d : Rat) + (1 - D) * (1 - D))) hD1mD_pos
      grind
    grind

theorem thm1c_q3_turboquant_kill_and_q4_isobit_dominance
    (sig2_3 sig2_4 c_qjl b_rnorm D sig2 : Rat)
    (hs3_0 : 0 ≤ sig2_3) (hs3_1 : sig2_3 ≤ (34542 : Rat) / 1000000 * (1 - (34542 : Rat) / 1000000))
    (hs4_0 : 0 ≤ sig2_4) (hs4_1 : sig2_4 ≤ (9497 : Rat) / 1000000 * (1 - (9497 : Rat) / 1000000))
    (hc : (223 : Rat) / 142 ≤ c_qjl) (hbr : 0 < b_rnorm)
    (hD0 : 0 < D) (hD1 : D < 1) (hs0 : 0 ≤ sig2) (hs1 : sig2 ≤ D * (1 - D)) :
    let D3 : Rat := (34542 : Rat) / 1000000
    let D4 : Rat := (9497 : Rat) / 1000000
    0 ≤ varGammaStar0 128 D3 sig2_3 ∧
    0 ≤ varGammaStar0 128 D4 sig2_4 ∧
    0 ≤ varGammaStar0 128 D sig2 ∧
    0 ≤ mseGammaStar 128 D sig2 1 ∧
    mseTQ 128 D3 sig2_3 0 c_qjl = varTQ0 128 D3 sig2_3 c_qjl ∧
    0 < mseTQ 128 D3 sig2_3 1 c_qjl ∧
    ((149 : Rat) / 100) * varGammaStar0 128 D3 sig2_3 < varTQ0 128 D3 sig2_3 c_qjl ∧
    ((160 : Rat) / 100) * varBare0 128 D3 sig2_3 < varTQ0 128 D3 sig2_3 c_qjl ∧
    ((17 : Rat) / 4 < (13 : Rat) / 4 + 1 + b_rnorm) ∧
    ((558 : Rat) / 100) * varGammaStar0 128 D4 sig2_4 < varTQ0 128 D3 sig2_3 c_qjl ∧
    (mseGammaStar 128 D4 sig2_4 1 < mseTQ 128 D3 sig2_3 1 c_qjl ↔
      128 * sig2_4 < ((1 - D4) * (1 - D4)) * (c_qjl * D3 - (D3 * D3 + sig2_3))) ∧
    (sig2_3 ≤ (1 : Rat) / 1000 → sig2_4 ≤ (18 : Rat) / 100000 →
      ((216 : Rat) / 100) * mseGammaStar 128 D4 sig2_4 1 < mseTQ 128 D3 sig2_3 1 c_qjl) ∧
    (mseGammaStar 128 D sig2 1 < mseBare 128 D sig2 1 ↔
      sig2 * (2 - D) < D * ((1 - D) * (1 - D))) ∧
    (sig2 < D * (1 - D) → mseBare 128 D sig2 0 < mseGammaStar 128 D sig2 0) := by
  dsimp only
  have hD3_pos : (0 : Rat) < (34542 : Rat) / 1000000 := by grind
  have h1mD3_pos : (0 : Rat) < 1 - (34542 : Rat) / 1000000 := by grind
  have h1mD4_pos : (0 : Rat) < 1 - (9497 : Rat) / 1000000 := by grind
  have hgk3_nn : 0 ≤ varGammaStar0 128 ((34542 : Rat) / 1000000) sig2_3 := by
    unfold varGammaStar0
    exact rat_div_nonneg (by grind) (by grind)
  have hgk4_nn : 0 ≤ varGammaStar0 128 ((9497 : Rat) / 1000000) sig2_4 := by
    unfold varGammaStar0
    exact rat_div_nonneg (by grind) (by grind)
  have hgkD_nn : 0 ≤ varGammaStar0 128 D sig2 := by
    unfold varGammaStar0
    have h1mD_pos : 0 < 1 - D := by grind
    have hden : 0 < ((1 - D) * (1 - D)) * (((128 : Nat) : Rat) - 1) :=
      rat_mul_pos (rat_mul_pos h1mD_pos h1mD_pos) (by grind)
    exact rat_div_nonneg (by grind) hden
  have hmsegk_nn : 0 ≤ mseGammaStar 128 D sig2 1 := by
    unfold mseGammaStar
    have h1mD_pos : 0 < 1 - D := by grind
    have h1mD2_pos : 0 < (1 - D) * (1 - D) := rat_mul_pos h1mD_pos h1mD_pos
    have hdiv_nn : 0 ≤ sig2 / ((1 - D) * (1 - D)) := rat_div_nonneg hs0 h1mD2_pos
    grind
  have hmsetq0 : mseTQ 128 ((34542 : Rat) / 1000000) sig2_3 0 c_qjl =
      varTQ0 128 ((34542 : Rat) / 1000000) sig2_3 c_qjl := by
    unfold mseTQ mseBare varTQ0; grind
  have hmsetq1_pos : 0 < mseTQ 128 ((34542 : Rat) / 1000000) sig2_3 1 c_qjl := by
    unfold mseTQ mseBare; grind
  -- Monotonicity of varTQ0 in c_qjl and sig2_3
  have htq_mono : varTQ0 128 ((34542 : Rat) / 1000000) 0 ((223 : Rat) / 142) ≤
      varTQ0 128 ((34542 : Rat) / 1000000) sig2_3 c_qjl := by
    unfold varTQ0 varBare0
    grind
  have hgk3_mono : varGammaStar0 128 ((34542 : Rat) / 1000000) sig2_3 ≤
      varGammaStar0 128 ((34542 : Rat) / 1000000) 0 := by
    unfold varGammaStar0
    grind
  have hbare3_mono : varBare0 128 ((34542 : Rat) / 1000000) sig2_3 ≤
      varBare0 128 ((34542 : Rat) / 1000000) 0 := by
    unfold varBare0
    grind
  have hgk4_mono : varGammaStar0 128 ((9497 : Rat) / 1000000) sig2_4 ≤
      varGammaStar0 128 ((9497 : Rat) / 1000000) 0 := by
    unfold varGammaStar0
    grind
  have hnum1 : ((149 : Rat) / 100) * varGammaStar0 128 ((34542 : Rat) / 1000000) 0 <
      varTQ0 128 ((34542 : Rat) / 1000000) 0 ((223 : Rat) / 142) := by
    unfold varGammaStar0 varTQ0 varBare0; grind
  have hnum2 : ((160 : Rat) / 100) * varBare0 128 ((34542 : Rat) / 1000000) 0 <
      varTQ0 128 ((34542 : Rat) / 1000000) 0 ((223 : Rat) / 142) := by
    unfold varTQ0 varBare0; grind
  have hnum3 : ((558 : Rat) / 100) * varGammaStar0 128 ((9497 : Rat) / 1000000) 0 <
      varTQ0 128 ((34542 : Rat) / 1000000) 0 ((223 : Rat) / 142) := by
    unfold varGammaStar0 varTQ0 varBare0; grind
  have hneedle_iff :
      mseGammaStar 128 ((9497 : Rat) / 1000000) sig2_4 1 <
        mseTQ 128 ((34542 : Rat) / 1000000) sig2_3 1 c_qjl ↔
      128 * sig2_4 <
        ((1 - (9497 : Rat) / 1000000) * (1 - (9497 : Rat) / 1000000)) *
          (c_qjl * ((34542 : Rat) / 1000000) -
            (((34542 : Rat) / 1000000) * ((34542 : Rat) / 1000000) + sig2_3)) := by
    unfold mseGammaStar mseTQ mseBare
    grind
  have hneedle_216 :
      sig2_3 ≤ (1 : Rat) / 1000 → sig2_4 ≤ (18 : Rat) / 100000 →
      ((216 : Rat) / 100) * mseGammaStar 128 ((9497 : Rat) / 1000000) sig2_4 1 <
        mseTQ 128 ((34542 : Rat) / 1000000) sig2_3 1 c_qjl := by
    intro hs3_hi hs4_hi
    unfold mseGammaStar mseTQ mseBare
    grind
  refine ⟨hgk3_nn, hgk4_nn, hgkD_nn, hmsegk_nn, hmsetq0, hmsetq1_pos,
          by grind, by grind, by grind, by grind, hneedle_iff, hneedle_216, ?_, ?_⟩
  · unfold mseGammaStar mseBare
    have h1mD_pos : 0 < 1 - D := by grind
    have h1mD2_pos : 0 < (1 - D) * (1 - D) := rat_mul_pos h1mD_pos h1mD_pos
    have hsimp1 : (1 : Rat) * (sig2 / ((1 - D) * (1 - D))) + (1 - 1) * varGammaStar0 128 D sig2 =
        sig2 / ((1 - D) * (1 - D)) := by grind
    have hsimp2 : (1 : Rat) * (D * D + sig2) + (1 - 1) * varBare0 128 D sig2 =
        D * D + sig2 := by grind
    rw [hsimp1, hsimp2, rat_div_lt_iff h1mD2_pos]
    constructor
    · intro h
      have hmul : sig2 * (D * (2 - D)) < D * (D * ((1 - D) * (1 - D))) := by grind
      by_cases hbad : D * ((1 - D) * (1 - D)) ≤ sig2 * (2 - D)
      · have := Rat.mul_nonneg (by grind : 0 ≤ D) (by grind : 0 ≤ sig2 * (2 - D) - D * ((1 - D) * (1 - D)))
        grind
      · grind
    · intro h
      have := rat_mul_pos hD0 (by grind : 0 < D * ((1 - D) * (1 - D)) - sig2 * (2 - D))
      grind
  · intro hsig_lt
    unfold mseBare mseGammaStar varBare0 varGammaStar0
    have hnum_pos : 0 < D * (1 - D) - sig2 := by grind
    have h1mD_pos : 0 < 1 - D := by grind
    have h1mD2_pos : 0 < (1 - D) * (1 - D) := rat_mul_pos h1mD_pos h1mD_pos
    have h1mD2_lt1 : (1 - D) * (1 - D) < 1 := by
      have := rat_mul_pos h1mD_pos hD0
      grind
    have hd127 : (0 : Rat) < ((128 : Nat) : Rat) - 1 := by grind
    have hden_pos : 0 < ((1 - D) * (1 - D)) * (((128 : Nat) : Rat) - 1) :=
      rat_mul_pos h1mD2_pos hd127
    have hsimp1 : (0 : Rat) * (D * D + sig2) + (1 - 0) * ((D * (1 - D) - sig2) / (((128 : Nat) : Rat) - 1)) =
        (D * (1 - D) - sig2) / (((128 : Nat) : Rat) - 1) := by grind
    have hsimp2 : (0 : Rat) * (sig2 / ((1 - D) * (1 - D))) +
        (1 - 0) * ((D * (1 - D) - sig2) / (((1 - D) * (1 - D)) * (((128 : Nat) : Rat) - 1))) =
        (D * (1 - D) - sig2) / (((1 - D) * (1 - D)) * (((128 : Nat) : Rat) - 1)) := by grind
    rw [hsimp1, hsimp2, rat_lt_div_iff hden_pos]
    have hcancel : (D * (1 - D) - sig2) / (((128 : Nat) : Rat) - 1) *
        (((1 - D) * (1 - D)) * (((128 : Nat) : Rat) - 1)) =
        (D * (1 - D) - sig2) * ((1 - D) * (1 - D)) := by
      have hne : ((128 : Nat) : Rat) - 1 ≠ 0 := by grind
      have h1 := Rat.div_mul_cancel (a := D * (1 - D) - sig2) hne
      grind
    rw [hcancel]
    have := rat_mul_pos hnum_pos (by grind : 0 < 1 - (1 - D) * (1 - D))
    grind

theorem thm1d_turboquant_high_distortion_negctrl
    (c_qjl : Rat) (hc0 : (223 : Rat) / 142 ≤ c_qjl) (hc1 : c_qjl ≤ (11 : Rat) / 7) :
    0 < varTQ0 128 ((2 : Rat) / 5) 0 c_qjl ∧
    varTQ0 128 ((2 : Rat) / 5) 0 c_qjl < varGammaStar0 128 ((2 : Rat) / 5) 0 := by
  have hpos : 0 < varTQ0 128 ((2 : Rat) / 5) 0 c_qjl := by
    unfold varTQ0 varBare0; grind
  have hmono : varTQ0 128 ((2 : Rat) / 5) 0 c_qjl ≤ varTQ0 128 ((2 : Rat) / 5) 0 ((11 : Rat) / 7) := by
    unfold varTQ0 varBare0; grind
  have hnum : varTQ0 128 ((2 : Rat) / 5) 0 ((11 : Rat) / 7) < varGammaStar0 128 ((2 : Rat) / 5) 0 := by
    unfold varTQ0 varBare0 varGammaStar0; grind
  exact ⟨hpos, by grind⟩

/-! ## Section 2: Family 2 Proofs (`SplitZip-Top15-Sentinel`) -/

private theorem dictLookup15Aux_some (dict : Fin 15 → Nat) (e : Nat) :
    ∀ (k : Nat) (hk : k ≤ 15) (idx : Fin 15),
      dictLookup15Aux dict e k hk = some idx → dict idx = e
  | 0, _, _, h => by simp [dictLookup15Aux] at h
  | k + 1, hk, idx, h => by
      simp only [dictLookup15Aux] at h
      cases hprev : dictLookup15Aux dict e k (Nat.le_of_succ_le hk) with
      | some j =>
          rw [hprev] at h
          have heq : j = idx := Option.some.inj h
          rw [← heq]
          exact dictLookup15Aux_some dict e k (Nat.le_of_succ_le hk) j hprev
      | none =>
          rw [hprev] at h
          dsimp only at h
          split at h
          · next hde =>
              have heq : ⟨k, hk⟩ = idx := Option.some.inj h
              rw [← heq]; exact hde
          · cases h

private theorem dictLookup15Aux_hit (dict : Fin 15 → Nat) (e : Nat) :
    ∀ (k : Nat) (hk : k ≤ 15) (i : Fin 15),
      i.val < k → dict i = e → ∃ idx : Fin 15, dictLookup15Aux dict e k hk = some idx
  | 0, _, i, hi, _ => by omega
  | k + 1, hk, i, hi, hde => by
      simp only [dictLookup15Aux]
      cases hprev : dictLookup15Aux dict e k (Nat.le_of_succ_le hk) with
      | some j => exact ⟨j, rfl⟩
      | none =>
          by_cases hik : i.val < k
          · obtain ⟨j, hj⟩ := dictLookup15Aux_hit dict e k (Nat.le_of_succ_le hk) i hik hde
            rw [hprev] at hj; cases hj
          · have hival : i = ⟨k, hk⟩ := Fin.ext (show i.val = k by omega)
            rw [hival] at hde
            simp [hde]

private theorem dictLookup15Aux_none (dict : Fin 15 → Nat) (e : Nat) :
    ∀ (k : Nat) (hk : k ≤ 15),
      (∀ i : Fin 15, i.val < k → dict i ≠ e) → dictLookup15Aux dict e k hk = none
  | 0, _, _ => rfl
  | k + 1, hk, hall => by
      simp only [dictLookup15Aux]
      have hprev : dictLookup15Aux dict e k (Nat.le_of_succ_le hk) = none :=
        dictLookup15Aux_none dict e k (Nat.le_of_succ_le hk)
          (fun i hi => hall i (Nat.lt_succ_of_lt hi))
      rw [hprev]
      have hne : dict ⟨k, hk⟩ ≠ e := hall ⟨k, hk⟩ (Nat.lt_succ_self k)
      simp [hne]

theorem thm2a_splitzip15_lossless_roundtrip_exact
    (dict : Fin 15 → Nat) (w c_esc : Nat) (hw : w < 65536) :
    sz15DecodeWord dict (sz15EncodeWord dict w) = w ∧
    ((sz15EncodeWord dict w).nib ≤ 15 ∧
      (sz15EncodeWord dict w).sm < 256 ∧
      (∀ raw, (sz15EncodeWord dict w).esc = some raw → raw < 256)) ∧
    ((∃ i : Fin 15, dict i = 0) → bf16Exp w = 0 →
      (sz15EncodeWord dict w).nib < 15 ∧
      sz15WordBits c_esc (sz15EncodeWord dict w) = 12) ∧
    ((∃ i : Fin 15, dict i = 0) →
      sz15WordBits c_esc (sz15EncodeWord dict 0) = 12 ∧
      sz15WordBits c_esc (sz15EncodeWord dict 32768) = 12) := by
  have hreassemble : bf16FromParts (bf16Exp w) (bf16SignMant w) = w := by
    unfold bf16FromParts bf16Exp bf16SignMant bf16Sign bf16Mant
    omega
  have hsm_lt : bf16SignMant w < 256 := by
    unfold bf16SignMant bf16Sign bf16Mant; omega
  have hexp_lt : bf16Exp w < 256 := by
    unfold bf16Exp; omega
  have hround : sz15DecodeWord dict (sz15EncodeWord dict w) = w := by
    cases hlu : dictLookup15 dict (bf16Exp w) with
    | some idx =>
        have henc : sz15EncodeWord dict w = { nib := idx.val, sm := bf16SignMant w, esc := none } := by
          unfold sz15EncodeWord; dsimp only; rw [hlu]
        have hde : dict idx = bf16Exp w := dictLookup15Aux_some dict (bf16Exp w) 15 (Nat.le_refl 15) idx hlu
        rw [henc]
        unfold sz15DecodeWord
        simp [idx.isLt, hde, hreassemble]
    | none =>
        have henc : sz15EncodeWord dict w = { nib := 15, sm := bf16SignMant w, esc := some (bf16Exp w) } := by
          unfold sz15EncodeWord; dsimp only; rw [hlu]
        rw [henc]
        unfold sz15DecodeWord
        simp [hreassemble]
  have hwidth : (sz15EncodeWord dict w).nib ≤ 15 ∧
      (sz15EncodeWord dict w).sm < 256 ∧
      (∀ raw, (sz15EncodeWord dict w).esc = some raw → raw < 256) := by
    cases hlu : dictLookup15 dict (bf16Exp w) with
    | some idx =>
        have henc : sz15EncodeWord dict w = { nib := idx.val, sm := bf16SignMant w, esc := none } := by
          unfold sz15EncodeWord; dsimp only; rw [hlu]
        rw [henc]
        refine ⟨Nat.le_of_lt idx.isLt, hsm_lt, ?_⟩
        intro raw hraw; simp at hraw
    | none =>
        have henc : sz15EncodeWord dict w = { nib := 15, sm := bf16SignMant w, esc := some (bf16Exp w) } := by
          unfold sz15EncodeWord; dsimp only; rw [hlu]
        rw [henc]
        refine ⟨Nat.le_refl 15, hsm_lt, ?_⟩
        intro raw hraw; simp at hraw; subst hraw; exact hexp_lt
  have hzero_hit : ∀ (v : Nat), (∃ i : Fin 15, dict i = 0) → bf16Exp v = 0 →
      (sz15EncodeWord dict v).nib < 15 ∧ sz15WordBits c_esc (sz15EncodeWord dict v) = 12 := by
    intro v ⟨i, hi⟩ hv0
    obtain ⟨idx, hidx⟩ := dictLookup15Aux_hit dict 0 15 (Nat.le_refl 15) i i.isLt hi
    have hlu : dictLookup15 dict (bf16Exp v) = some idx := by
      unfold dictLookup15; rw [hv0]; exact hidx
    have henc : sz15EncodeWord dict v = { nib := idx.val, sm := bf16SignMant v, esc := none } := by
      unfold sz15EncodeWord; dsimp only; rw [hlu]
    rw [henc]
    unfold sz15WordBits
    have hlt : idx.val < 15 := idx.isLt
    have hne : idx.val ≠ 15 := by omega
    simp [hlt, hne]
  refine ⟨hround, hwidth, hzero_hit w, ?_⟩
  intro h0
  exact ⟨(hzero_hit 0 h0 (by decide)).2, (hzero_hit 32768 h0 (by decide)).2⟩

private theorem sz15EscapeCount_injectZeros_le (dict : Fin 15 → Nat)
    (h0 : ∃ i : Fin 15, dict i = 0) :
    ∀ (mask : List Bool) (exps : List Nat),
      sz15EscapeCount dict (injectZeros mask exps) ≤ sz15EscapeCount dict exps
  | [], _ => Nat.le_refl _
  | _ :: _, [] => by simp [injectZeros]
  | true :: ms, e :: es => by
      obtain ⟨i, hi⟩ := h0
      obtain ⟨idx, hidx⟩ := dictLookup15Aux_hit dict 0 15 (Nat.le_refl 15) i i.isLt hi
      have hlu0 : dictLookup15 dict 0 = some idx := hidx
      simp only [injectZeros, sz15EscapeCount, hlu0]
      have ih := sz15EscapeCount_injectZeros_le dict ⟨i, hi⟩ ms es
      omega
  | false :: ms, e :: es => by
      simp only [injectZeros, sz15EscapeCount]
      have ih := sz15EscapeCount_injectZeros_le dict h0 ms es
      omega

theorem thm2b_splitzip15_zero_immunity_and_1p30_preservation
    (dict : Fin 15 → Nat) (mask : List Bool) (exps : List Nat)
    (c_esc eps_nz p0 p1 eps15 : Rat)
    (hc : 0 ≤ c_esc) (henz0 : 0 ≤ eps_nz) (he15 : 0 ≤ eps15)
    (hp0 : 0 ≤ p0) (hp01 : p0 ≤ p1) (hp1 : p1 ≤ 1) :
    ((∃ i : Fin 15, dict i = 0) →
      sz15EscapeCount dict (injectZeros mask exps) ≤ sz15EscapeCount dict exps) ∧
    sz15Bits c_esc ((1 - p1) * eps_nz) ≤ sz15Bits c_esc ((1 - p0) * eps_nz) ∧
    (eps_nz = 0 → sz15Bits c_esc ((1 - p0) * eps_nz) = 12 ∧
      (16 : Rat) / sz15Bits c_esc ((1 - p0) * eps_nz) = (4 : Rat) / 3) ∧
    ((13 : Rat) / 10 ≤ (16 : Rat) / sz15Bits c_esc eps15 ↔ c_esc * eps15 ≤ (4 : Rat) / 13) ∧
    (eps_nz ≤ (3 : Rat) / 200 →
      (13 : Rat) / 10 < (16 : Rat) / sz15Bits 16 ((1 - p0) * eps_nz)) := by
  refine ⟨fun h0 => sz15EscapeCount_injectZeros_le dict h0 mask exps, ?_, ?_, ?_, ?_⟩
  · unfold sz15Bits
    have hdiff : 0 ≤ (p1 - p0) * eps_nz := Rat.mul_nonneg (by grind) henz0
    have hmul : 0 ≤ c_esc * ((p1 - p0) * eps_nz) := Rat.mul_nonneg hc hdiff
    grind
  · intro h0; subst h0; unfold sz15Bits; grind
  · unfold sz15Bits
    have hden : 0 < 12 + c_esc * eps15 := by
      have := Rat.mul_nonneg hc he15; grind
    rw [rat_le_div_iff hden]
    grind
  · intro henz_hi
    unfold sz15Bits
    have h1mp0_ge : 0 ≤ 1 - p0 := by grind
    have h1mp0_le : 1 - p0 ≤ 1 := by grind
    have hprod_ge : 0 ≤ (1 - p0) * eps_nz := Rat.mul_nonneg h1mp0_ge henz0
    have hprod_le : (1 - p0) * eps_nz ≤ (3 : Rat) / 200 := by
      have h1 := Rat.mul_nonneg (by grind : 0 ≤ 1 - (1 - p0)) henz0
      grind
    have hden : 0 < 12 + 16 * ((1 - p0) * eps_nz) := by grind
    rw [rat_lt_div_iff hden]
    grind

theorem thm2c_splitzip15_storage_crossovers (c_esc e7 e15 e16 : Rat) :
    (sz15Bits c_esc e15 < loomV1Bits e7 ↔ c_esc * e15 + 1 < 8 * e7) ∧
    (sz15Bits 16 e15 < loomV1Bits e7 ↔ (1 : Rat) / 8 < e7 - 2 * e15) ∧
    (sz15Bits c_esc e15 < sz16Bits e16 ↔ c_esc * e15 < 24 * e16) ∧
    (sz15Bits 16 e15 < sz16Bits e16 ↔ 2 * e15 < 3 * e16) ∧
    (sz15Bits 24 e15 - sz16Bits e16 = 24 * (e15 - e16)) := by
  unfold sz15Bits loomV1Bits sz16Bits
  grind

theorem thm2d_splitzip15_missing_zero_promotion_negctrl
    (dict : Fin 15 → Nat) (hno0 : ∀ i : Fin 15, dict i ≠ 0) :
    (sz15EncodeWord dict 0).nib = 15 ∧
    sz15WordBits 16 (sz15EncodeWord dict 0) = 28 ∧
    (16 : Rat) / sz15Bits 16 ((1 : Rat) / 10) = (20 : Rat) / 17 ∧
    (16 : Rat) / sz15Bits 16 ((1 : Rat) / 10) < (13 : Rat) / 10 := by
  have hnone : dictLookup15 dict 0 = none :=
    dictLookup15Aux_none dict 0 15 (Nat.le_refl 15) (fun i _ => hno0 i)
  have hbf0 : bf16Exp 0 = 0 := by decide
  have henc0 : sz15EncodeWord dict 0 = { nib := 15, sm := bf16SignMant 0, esc := some 0 } := by
    unfold sz15EncodeWord; dsimp only; rw [hbf0, hnone]
  refine ⟨by rw [henc0], by rw [henc0]; unfold sz15WordBits; decide,
          by unfold sz15Bits; grind, by unfold sz15Bits; grind⟩

/-! ## Section 3: Family 3 Proofs (`OSQ-(4+4+2)` 2-Term `SDOT` & Rep-Tile Refinement) -/

private theorem osqCellMid_8_formula (R : Rat) (c0 c1 : Nat) :
    osqCellMid R 8 (osqCode8 c0 c1) =
      (R / 256) * (2 * (osqByteHi c0 c1 : Rat) + 1) := by
  unfold osqCellMid osqWidth osqByteHi osqCode8
  have h256 : ((2 ^ 8 : Nat) : Rat) = (256 : Rat) := by rfl
  rw [h256]
  have hcast : ((2 * (16 * c0 + c1) + 1 : Nat) : Rat) = 2 * ((16 * c0 + c1 : Nat) : Rat) + 1 := by
    simp [Rat.natCast_add, Rat.natCast_mul]
  have hcastI : (((((16 * c0 + c1 : Nat) : Int) - 128 : Int) : Rat)) =
      ((16 * c0 + c1 : Nat) : Rat) - 128 := by
    rw [Rat.intCast_sub, Rat.intCast_natCast]; rfl
  rw [hcast, hcastI]
  grind

private theorem osqCellMid_10_formula (R : Rat) (c0 c1 c2 : Nat) :
    osqCellMid R 10 (osqCode10 c0 c1 c2) =
      (R / 1024) * (8 * (osqByteHi c0 c1 : Rat) + 2 * ((c2 : Int) : Rat) + 1) := by
  unfold osqCellMid osqWidth osqByteHi osqCode10 osqCode8
  have h1024 : ((2 ^ 10 : Nat) : Rat) = (1024 : Rat) := by rfl
  rw [h1024]
  have hcast : ((2 * (4 * (16 * c0 + c1) + c2) + 1 : Nat) : Rat) =
      8 * ((16 * c0 + c1 : Nat) : Rat) + 2 * (c2 : Rat) + 1 := by
    simp [Rat.natCast_add, Rat.natCast_mul]; grind
  have hcastI : (((((16 * c0 + c1 : Nat) : Int) - 128 : Int) : Rat)) =
      ((16 * c0 + c1 : Nat) : Rat) - 128 := by
    rw [Rat.intCast_sub, Rat.intCast_natCast]; rfl
  have hc2I : ((c2 : Int) : Rat) = (c2 : Rat) := Rat.intCast_natCast c2
  rw [hcast, hcastI, hc2I]
  grind

private theorem sdot_osq8_ind (R s_hi s_lo : Rat) :
    ∀ (q_hi q_lo : List Int) (planes : List (Nat × Nat × Nat)),
      q_hi.length = planes.length → q_lo.length = planes.length →
      vdot (splitQueryVec s_hi s_lo q_hi q_lo) (osqVec8 R planes) =
        (R / 256) *
          (2 * (s_hi * (vdotInt q_hi (osqPlaneHi planes) : Rat) +
                s_lo * (vdotInt q_lo (osqPlaneHi planes) : Rat)) +
           vsum (splitQueryVec s_hi s_lo q_hi q_lo))
  | [], [], [], _, _ => by
      simp [splitQueryVec, vscale, vadd, vratOfInt, osqVec8, vdot, vdotInt, vsum]; grind
  | qh :: qhs, ql :: qls, (c0, c1, c2) :: rest, hl1, hl2 => by
      simp only [List.length_cons, Nat.add_right_cancel_iff] at hl1 hl2
      have ih := sdot_osq8_ind R s_hi s_lo qhs qls rest hl1 hl2
      simp only [splitQueryVec, vratOfInt, vscale, vadd, osqVec8, osqPlaneHi, vdot, vdotInt, vsum]
      simp only [splitQueryVec] at ih
      rw [ih, osqCellMid_8_formula]
      simp only [Rat.intCast_add, Rat.intCast_mul]
      grind
  | [], _, _ :: _, h, _ => by simp at h
  | _ :: _, [], _ :: _, _, h => by simp at h
  | _ :: _, _, [], h, _ => by simp at h
  | [], _ :: _, [], _, h => by simp at h

private theorem sdot_osq10_ind (R s_hi s_lo : Rat) :
    ∀ (q_hi q_lo : List Int) (planes : List (Nat × Nat × Nat)),
      q_hi.length = planes.length → q_lo.length = planes.length →
      vdot (splitQueryVec s_hi s_lo q_hi q_lo) (osqVec10 R planes) =
        (R / 1024) *
          (8 * (s_hi * (vdotInt q_hi (osqPlaneHi planes) : Rat) +
                s_lo * (vdotInt q_lo (osqPlaneHi planes) : Rat)) +
           2 * (s_hi * (vdotInt q_hi (osqPlaneC2 planes) : Rat) +
                s_lo * (vdotInt q_lo (osqPlaneC2 planes) : Rat)) +
           vsum (splitQueryVec s_hi s_lo q_hi q_lo))
  | [], [], [], _, _ => by
      simp [splitQueryVec, vscale, vadd, vratOfInt, osqVec10, vdot, vdotInt, vsum]; grind
  | qh :: qhs, ql :: qls, (c0, c1, c2) :: rest, hl1, hl2 => by
      simp only [List.length_cons, Nat.add_right_cancel_iff] at hl1 hl2
      have ih := sdot_osq10_ind R s_hi s_lo qhs qls rest hl1 hl2
      simp only [splitQueryVec, vratOfInt, vscale, vadd, osqVec10, osqPlaneHi, osqPlaneC2, vdot, vdotInt, vsum]
      simp only [splitQueryVec] at ih
      rw [ih, osqCellMid_10_formula]
      simp only [Rat.intCast_add, Rat.intCast_mul]
      grind
  | [], _, _ :: _, h, _ => by simp at h
  | _ :: _, [], _ :: _, _, h => by simp at h
  | _ :: _, _, [], h, _ => by simp at h
  | [], _ :: _, [], _, h => by simp at h

theorem thm3a_osq442_bitplane_sdot_exact_identity
    (c0 c1 c2 : Nat) (hc0 : c0 < 16) (hc1 : c1 < 16) (hc2 : c2 < 4)
    (R s_hi s_lo : Rat)
    (q_hi q_lo : List Int) (planes : List (Nat × Nat × Nat))
    (hl1 : q_hi.length = planes.length) (hl2 : q_lo.length = planes.length) :
    let q := splitQueryVec s_hi s_lo q_hi q_lo
    let bhi := osqPlaneHi planes
    let pc2 := osqPlaneC2 planes
    (-128 : Int) ≤ osqByteHi c0 c1 ∧ osqByteHi c0 c1 ≤ 127 ∧
    osqCode10 c0 c1 c2 < 1024 ∧
    2 * (osqCode10 c0 c1 c2 : Int) - 1023 = 8 * osqByteHi c0 c1 + 2 * (c2 : Int) + 1 ∧
    vdot q (osqVec8 R planes) =
      (R / 256) * (2 * (s_hi * (vdotInt q_hi bhi : Rat) + s_lo * (vdotInt q_lo bhi : Rat)) + vsum q) ∧
    vdot q (osqVec10 R planes) =
      (R / 1024) *
        (8 * (s_hi * (vdotInt q_hi bhi : Rat) + s_lo * (vdotInt q_lo bhi : Rat)) +
         2 * (s_hi * (vdotInt q_hi pc2 : Rat) + s_lo * (vdotInt q_lo pc2 : Rat)) + vsum q) := by
  refine ⟨?_, ?_, ?_, ?_, sdot_osq8_ind R s_hi s_lo q_hi q_lo planes hl1 hl2,
          sdot_osq10_ind R s_hi s_lo q_hi q_lo planes hl1 hl2⟩
  · unfold osqByteHi osqCode8; omega
  · unfold osqByteHi osqCode8; omega
  · unfold osqCode10 osqCode8; omega
  · unfold osqCode10 osqByteHi osqCode8; omega

private theorem holder_linf_l1 (B : Rat) :
    ∀ (e d : List Rat), e.length = d.length → (∀ x ∈ e, rabs x ≤ B) →
      rabs (vdot e d) ≤ B * vnorm1 d
  | [], [], _, _ => by simp [vdot, vnorm1, rabs_zero]
  | _ :: _, [], h, _ => by simp at h
  | [], _ :: _, h, _ => by simp at h
  | x :: xs, y :: ys, hlen, hbound => by
      simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
      have hx : rabs x ≤ B := hbound x (List.Mem.head xs)
      have hxs : ∀ z ∈ xs, rabs z ≤ B := fun z hz => hbound z (List.Mem.tail x hz)
      have ih := holder_linf_l1 B xs ys hlen hxs
      simp only [vdot, vnorm1]
      have htri := rabs_add_le (x * y) (vdot xs ys)
      have hprod := rabs_mul_le (b := y) hx
      grind

theorem thm3b_split_query_2term_vs_1term_error_separation
    (M : Rat) (hM : 0 < M) (e1 e2 d : List Rat)
    (hl1 : e1.length = d.length) (hl2 : e2.length = d.length)
    (he1 : ∀ x ∈ e1, rabs x ≤ (M / 127) / 2)
    (he2 : ∀ x ∈ e2, rabs x ≤ ((M / 127) / 254) / 2) :
    rabs (vdot e1 d) ≤ (M / 254) * vnorm1 d ∧
    rabs (vdot e2 d) ≤ (M / 64516) * vnorm1 d ∧
    254 * (M / 64516) = M / 254 ∧
    (∃ (ew dw : List Rat), ew.length = 1 ∧ dw.length = 1 ∧
      (∀ x ∈ ew, rabs x ≤ (M / 127) / 2) ∧
      vnorm1 dw = 1 ∧ rabs (vdot ew dw) = (M / 254) * vnorm1 dw) ∧
    (63 : Rat) * ((1 : Rat) / 64516) < (1 : Rat) / 1024 ∧
    (4 : Rat) * ((1 : Rat) / 1024) < (1 : Rat) / 254 := by
  have hb1 : (M / 127) / 2 = M / 254 := by grind
  have hb2 : ((M / 127) / 254) / 2 = M / 64516 := by grind
  refine ⟨?_, ?_, by grind, ?_, by grind, by grind⟩
  · rw [← hb1]; exact holder_linf_l1 ((M / 127) / 2) e1 d hl1 he1
  · rw [← hb2]; exact holder_linf_l1 (((M / 127) / 254) / 2) e2 d hl2 he2
  · refine ⟨[M / 254], [1], rfl, rfl, ?_, ?_, ?_⟩
    · intro x hx
      simp only [List.mem_singleton] at hx
      subst hx
      have hpos : 0 ≤ M / 254 := by grind
      have habs : rabs (M / 254) = M / 254 := by unfold rabs; simp [hpos]
      rw [habs, hb1]; exact Rat.le_refl
    · simp [vnorm1, rabs]; grind
    · have hpos : 0 ≤ M / 254 := by grind
      simp [vdot, vnorm1, rabs]; grind

private theorem sumRange_two_k_plus_one (m : Nat) :
    sumRange (fun k => ((2 * k + 1 : Nat) : Rat)) m = ((m : Rat) * (m : Rat)) := by
  induction m with
  | zero => simp [sumRange]
  | succ n ih =>
      simp only [sumRange, ih]
      have h1 : ((2 * n + 1 : Nat) : Rat) = 2 * (n : Rat) + 1 := by simp [Rat.natCast_add, Rat.natCast_mul]
      have h2 : ((n + 1 : Nat) : Rat) = (n : Rat) + 1 := by simp [Rat.natCast_add]
      rw [h1, h2]; grind

private theorem nat_pow2_pos_rat (b : Nat) : (0 : Rat) < ((2 ^ b : Nat) : Rat) :=
  rat_natCast_lt (Nat.pow_pos (by omega))

private theorem nat_pow4_pos_rat (b : Nat) : (0 : Rat) < ((4 ^ b : Nat) : Rat) :=
  rat_natCast_lt (Nat.pow_pos (by omega))

private theorem osqWidth_add (R : Rat) (b1 b2 : Nat) :
    osqWidth R (b1 + b2) = osqWidth R b1 / ((2 ^ b2 : Nat) : Rat) := by
  unfold osqWidth
  have hp : 2 ^ (b1 + b2) = 2 ^ b1 * 2 ^ b2 := Nat.pow_add 2 b1 b2
  have hcast : ((2 ^ (b1 + b2) : Nat) : Rat) = ((2 ^ b1 : Nat) : Rat) * ((2 ^ b2 : Nat) : Rat) := by
    rw [hp]; simp [Rat.natCast_mul]
  rw [hcast]
  have h1 : ((2 ^ b1 : Nat) : Rat) ≠ 0 := by
    have := nat_pow2_pos_rat b1; grind
  have h2 : ((2 ^ b2 : Nat) : Rat) ≠ 0 := by
    have := nat_pow2_pos_rat b2; grind
  have h12 : ((2 ^ b1 : Nat) : Rat) * ((2 ^ b2 : Nat) : Rat) ≠ 0 := by
    have := rat_mul_pos (nat_pow2_pos_rat b1) (nat_pow2_pos_rat b2); grind
  apply (rat_div_eq_iff h12).mpr
  have hc1 := Rat.div_mul_cancel (a := 2 * R) h1
  have hc2 := Rat.div_mul_cancel (a := (2 * R) / ((2 ^ b1 : Nat) : Rat)) h2
  grind

theorem thm3c_osq_uniform_reptile_nested_refinement
    (R : Rat) (hR : 0 < R) (b1 b2 u v : Nat) (hv : v < 2 ^ b2) :
    (2 ^ b2 * u + v) / 2 ^ b2 = u ∧
    (2 ^ b2 * u + v) % 2 ^ b2 = v ∧
    osqCellLo R b1 u ≤ osqCellLo R (b1 + b2) (2 ^ b2 * u + v) ∧
    osqCellHi R (b1 + b2) (2 ^ b2 * u + v) ≤ osqCellHi R b1 u ∧
    sumRange (fun _ => osqWidth R (b1 + b2)) (2 ^ b2) = osqWidth R b1 ∧
    sumRange (fun k => osqCellMid R (b1 + b2) (2 ^ b2 * u + k)) (2 ^ b2) / ((2 ^ b2 : Nat) : Rat) =
      osqCellMid R b1 u ∧
    osqUniformCellMSE R (b1 + b2) = osqUniformCellMSE R b1 / ((4 ^ b2 : Nat) : Rat) ∧
    (osqWidth R 4 / 2 = R / 16 ∧ osqWidth R 8 / 2 = R / 256 ∧ osqWidth R 10 / 2 = R / 1024 ∧
      osqUniformCellMSE R 8 = osqUniformCellMSE R 4 / 256 ∧
      osqUniformCellMSE R 10 = osqUniformCellMSE R 8 / 16 ∧
      osqUniformCellMSE R 10 = osqUniformCellMSE R 4 / 4096) := by
  have hm_pos_nat : 0 < 2 ^ b2 := Nat.pow_pos (by omega)
  have hm_pos : (0 : Rat) < ((2 ^ b2 : Nat) : Rat) := nat_pow2_pos_rat b2
  have hm_ne : ((2 ^ b2 : Nat) : Rat) ≠ 0 := by grind
  have hw_pos : 0 < osqWidth R (b1 + b2) := by
    unfold osqWidth; exact rat_div_pos (by grind) (nat_pow2_pos_rat (b1 + b2))
  have hw_add := osqWidth_add R b1 b2
  have hm_mul_w : ((2 ^ b2 : Nat) : Rat) * osqWidth R (b1 + b2) = osqWidth R b1 := by
    rw [hw_add]
    have := Rat.div_mul_cancel (a := osqWidth R b1) hm_ne
    grind
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [Nat.mul_add_div hm_pos_nat, Nat.div_eq_of_lt hv]; omega
  · rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hv]
  · unfold osqCellLo
    have hcast : ((2 ^ b2 * u + v : Nat) : Rat) = ((2 ^ b2 : Nat) : Rat) * (u : Rat) + (v : Rat) := by
      simp [Rat.natCast_add, Rat.natCast_mul]
    rw [hcast]
    have hv_nn : (0 : Rat) ≤ (v : Rat) := rat_natCast_le (Nat.zero_le v)
    have hprod_nn : 0 ≤ (v : Rat) * osqWidth R (b1 + b2) := Rat.mul_nonneg hv_nn (by grind)
    have heq : (((2 ^ b2 : Nat) : Rat) * (u : Rat) + (v : Rat)) * osqWidth R (b1 + b2) =
        (u : Rat) * osqWidth R b1 + (v : Rat) * osqWidth R (b1 + b2) := by
      rw [← hm_mul_w]; grind
    grind
  · unfold osqCellHi
    have hle : 2 ^ b2 * u + v + 1 ≤ 2 ^ b2 * (u + 1) := by
      rw [Nat.mul_add, Nat.mul_one]; omega
    have hle_rat : ((2 ^ b2 * u + v + 1 : Nat) : Rat) ≤ ((2 ^ b2 : Nat) : Rat) * ((u + 1 : Nat) : Rat) := by
      have : ((2 ^ b2 * u + v + 1 : Nat) : Rat) ≤ ((2 ^ b2 * (u + 1) : Nat) : Rat) := rat_natCast_le hle
      simpa [Rat.natCast_mul] using this
    have hdiff_nn : 0 ≤ (((2 ^ b2 : Nat) : Rat) * ((u + 1 : Nat) : Rat) - ((2 ^ b2 * u + v + 1 : Nat) : Rat)) *
        osqWidth R (b1 + b2) := Rat.mul_nonneg (by grind) (by grind)
    have heq : ((2 ^ b2 : Nat) : Rat) * ((u + 1 : Nat) : Rat) * osqWidth R (b1 + b2) =
        ((u + 1 : Nat) : Rat) * osqWidth R b1 := by
      rw [← hm_mul_w]; grind
    grind
  · rw [sumRange_const, hm_mul_w]
  · have hsum_mid :
        sumRange (fun k => osqCellMid R (b1 + b2) (2 ^ b2 * u + k)) (2 ^ b2) =
        ((2 ^ b2 : Nat) : Rat) * osqCellMid R b1 u := by
      unfold osqCellMid
      have hdecomp :
          sumRange (fun k => -R + ((2 * (2 ^ b2 * u + k) + 1 : Nat) : Rat) * (osqWidth R (b1 + b2) / 2)) (2 ^ b2) =
          sumRange (fun k => (-R + ((2 * (2 ^ b2 * u) : Nat) : Rat) * (osqWidth R (b1 + b2) / 2)) +
            ((2 * k + 1 : Nat) : Rat) * (osqWidth R (b1 + b2) / 2)) (2 ^ b2) := by
        apply sumRange_congr; intro k _
        have hcast : ((2 * (2 ^ b2 * u + k) + 1 : Nat) : Rat) =
            ((2 * (2 ^ b2 * u) : Nat) : Rat) + ((2 * k + 1 : Nat) : Rat) := by
          have : 2 * (2 ^ b2 * u + k) + 1 = 2 * (2 ^ b2 * u) + (2 * k + 1) := by omega
          rw [this]; simp [Rat.natCast_add]
        rw [hcast]; grind
      rw [hdecomp, sumRange_add, sumRange_const, sumRange_mul_right, sumRange_two_k_plus_one]
      have hc1 : ((2 * (2 ^ b2 * u) : Nat) : Rat) = 2 * ((2 ^ b2 : Nat) : Rat) * (u : Rat) := by
        simp [Rat.natCast_mul]; grind
      have hc2 : ((2 * u + 1 : Nat) : Rat) = 2 * (u : Rat) + 1 := by
        simp [Rat.natCast_add, Rat.natCast_mul]
      rw [hc1, hc2]
      have : ((2 ^ b2 : Nat) : Rat) * (osqWidth R (b1 + b2) / 2) = osqWidth R b1 / 2 := by
        rw [← hm_mul_w]; grind
      grind
    rw [hsum_mid]
    exact (rat_div_eq_iff hm_ne).mpr (by grind)
  · unfold osqUniformCellMSE
    rw [hw_add]
    have h4eq : ((4 ^ b2 : Nat) : Rat) = ((2 ^ b2 : Nat) : Rat) * ((2 ^ b2 : Nat) : Rat) := by
      have : 4 ^ b2 = 2 ^ b2 * 2 ^ b2 := by
        rw [← Nat.mul_pow]
      rw [this]; simp [Rat.natCast_mul]
    rw [h4eq]
    have h4ne : ((2 ^ b2 : Nat) : Rat) * ((2 ^ b2 : Nat) : Rat) ≠ 0 := by
      have := rat_mul_pos hm_pos hm_pos; grind
    have hc1 := Rat.div_mul_cancel (a := osqWidth R b1) hm_ne
    symm
    exact (rat_div_eq_iff h4ne).mpr (by grind)
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · unfold osqWidth; have : ((2 ^ 4 : Nat) : Rat) = 16 := rfl
      rw [this]; grind
    · unfold osqWidth; have : ((2 ^ 8 : Nat) : Rat) = 256 := rfl
      rw [this]; grind
    · unfold osqWidth; have : ((2 ^ 10 : Nat) : Rat) = 1024 := rfl
      rw [this]; grind
    · unfold osqUniformCellMSE osqWidth
      have h4 : ((2 ^ 4 : Nat) : Rat) = 16 := rfl
      have h8 : ((2 ^ 8 : Nat) : Rat) = 256 := rfl
      rw [h4, h8]; grind
    · unfold osqUniformCellMSE osqWidth
      have h8 : ((2 ^ 8 : Nat) : Rat) = 256 := rfl
      have h10 : ((2 ^ 10 : Nat) : Rat) = 1024 := rfl
      rw [h8, h10]; grind
    · unfold osqUniformCellMSE osqWidth
      have h4 : ((2 ^ 4 : Nat) : Rat) = 16 := rfl
      have h10 : ((2 ^ 10 : Nat) : Rat) = 1024 := rfl
      rw [h4, h10]; grind

theorem thm3d_osq_pointwise_midpoint_negctrl (R : Rat) (hR : 0 < R) (u : Nat) :
    let x := osqCellMid R 4 u
    rabs (x - osqCellMid R 4 u) = 0 ∧
    rabs (x - osqCellMid R 8 (16 * u + 7)) = R / 256 ∧
    rabs (x - osqCellMid R 8 (16 * u + 8)) = R / 256 ∧
    (∀ k : Nat, R / 256 ≤ rabs (x - osqCellMid R 8 k) ∧
      rabs (x - osqCellMid R 4 u) < rabs (x - osqCellMid R 8 k)) := by
  dsimp only
  have hdiff_k : ∀ k : Nat,
      osqCellMid R 4 u - osqCellMid R 8 k =
        (R / 256) * (((32 * u + 16 : Nat) : Rat) - ((2 * k + 1 : Nat) : Rat)) := by
    intro k
    unfold osqCellMid osqWidth
    have h4 : ((2 ^ 4 : Nat) : Rat) = 16 := rfl
    have h8 : ((2 ^ 8 : Nat) : Rat) = 256 := rfl
    rw [h4, h8]
    have hc1 : ((2 * u + 1 : Nat) : Rat) = 2 * (u : Rat) + 1 := by simp [Rat.natCast_add, Rat.natCast_mul]
    have hc2 : ((32 * u + 16 : Nat) : Rat) = 32 * (u : Rat) + 16 := by simp [Rat.natCast_add, Rat.natCast_mul]
    have hc3 : ((2 * k + 1 : Nat) : Rat) = 2 * (k : Rat) + 1 := by simp [Rat.natCast_add, Rat.natCast_mul]
    rw [hc1, hc2, hc3]; grind
  have h0 : rabs (osqCellMid R 4 u - osqCellMid R 4 u) = 0 := by
    have : osqCellMid R 4 u - osqCellMid R 4 u = 0 := by grind
    rw [this]; exact rabs_zero
  have hpos : 0 < R / 256 := by grind
  have hnn : (0 : Rat) ≤ R / 256 := by grind
  have habs7 : rabs (osqCellMid R 4 u - osqCellMid R 8 (16 * u + 7)) = R / 256 := by
    rw [hdiff_k (16 * u + 7)]
    have hc : ((32 * u + 16 : Nat) : Rat) - ((2 * (16 * u + 7) + 1 : Nat) : Rat) = 1 := by
      simp [Rat.natCast_add, Rat.natCast_mul]; grind
    rw [hc]
    have : (R / 256) * 1 = R / 256 := by grind
    rw [this]; unfold rabs; simp [hnn]
  have habs8 : rabs (osqCellMid R 4 u - osqCellMid R 8 (16 * u + 8)) = R / 256 := by
    rw [hdiff_k (16 * u + 8)]
    have hc : ((32 * u + 16 : Nat) : Rat) - ((2 * (16 * u + 8) + 1 : Nat) : Rat) = -1 := by
      simp [Rat.natCast_add, Rat.natCast_mul]; grind
    rw [hc]
    have : (R / 256) * (-1) = -(R / 256) := by grind
    rw [this, rabs_neg]; unfold rabs; simp [hnn]
  have hall : ∀ k : Nat, R / 256 ≤ rabs (osqCellMid R 4 u - osqCellMid R 8 k) ∧
      rabs (osqCellMid R 4 u - osqCellMid R 4 u) < rabs (osqCellMid R 4 u - osqCellMid R 8 k) := by
    intro k
    have hge : R / 256 ≤ rabs (osqCellMid R 4 u - osqCellMid R 8 k) := by
      rw [hdiff_k k]
      by_cases hcmp : k ≤ 16 * u + 7
      · have hnat : 2 * k + 1 + 1 ≤ 32 * u + 16 := by omega
        have hrat : ((2 * k + 1 : Nat) : Rat) + 1 ≤ ((32 * u + 16 : Nat) : Rat) := by
          have := rat_natCast_le hnat
          simpa [Rat.natCast_add] using this
        have hdiff_ge1 : (1 : Rat) ≤ ((32 * u + 16 : Nat) : Rat) - ((2 * k + 1 : Nat) : Rat) := by grind
        have hprod_ge : R / 256 ≤ (R / 256) * (((32 * u + 16 : Nat) : Rat) - ((2 * k + 1 : Nat) : Rat)) := by
          have := Rat.mul_nonneg hnn (by grind : 0 ≤ (((32 * u + 16 : Nat) : Rat) - ((2 * k + 1 : Nat) : Rat)) - 1)
          grind
        have hprod_nn : 0 ≤ (R / 256) * (((32 * u + 16 : Nat) : Rat) - ((2 * k + 1 : Nat) : Rat)) := by grind
        simp only [rabs, hprod_nn, ite_true]; exact hprod_ge
      · have hnat : 32 * u + 16 + 1 ≤ 2 * k + 1 := by omega
        have hrat : ((32 * u + 16 : Nat) : Rat) + 1 ≤ ((2 * k + 1 : Nat) : Rat) := by
          have := rat_natCast_le hnat
          simpa [Rat.natCast_add] using this
        have hdiff_le : ((32 * u + 16 : Nat) : Rat) - ((2 * k + 1 : Nat) : Rat) ≤ -1 := by grind
        have hprod_le : (R / 256) * (((32 * u + 16 : Nat) : Rat) - ((2 * k + 1 : Nat) : Rat)) ≤ -(R / 256) := by
          have := Rat.mul_nonneg hnn (by grind : 0 ≤ -1 - (((32 * u + 16 : Nat) : Rat) - ((2 * k + 1 : Nat) : Rat)))
          grind
        have hprod_neg : ¬ (0 ≤ (R / 256) * (((32 * u + 16 : Nat) : Rat) - ((2 * k + 1 : Nat) : Rat))) := by grind
        simp only [rabs, hprod_neg, ite_false]; grind
    exact ⟨hge, by rw [h0]; grind⟩
  exact ⟨h0, habs7, habs8, hall⟩

/-! ## Section 4: Family 4 Proofs (`BM25 min(EF128, OptPFD128)`) -/

theorem thm4a_ef128_exact_bits_and_optpfd128_crossover
    (h_ef l U q b b_exc e : Nat)
    (hU_lo : 128 * 2 ^ l ≤ U) (hU_hi : U < 256 * 2 ^ l) :
    (128 ≤ U / 2 ^ l ∧ U / 2 ^ l ≤ 255 ∧
      h_ef + 128 * (l + 2) ≤ ef128Bits h_ef l (U / 2 ^ l) ∧
      ef128Bits h_ef l (U / 2 ^ l) ≤ h_ef + 128 * (l + 3) - 1) ∧
    (ef128Bits h_ef l q < optpfd128Bits b b_exc e ↔
      ((h_ef : Int) + (q : Int) - 16) + 128 * ((l : Int) + 1 - (b : Int)) <
        ((e * (8 + b_exc) : Nat) : Int)) := by
  have hp : 0 < 2 ^ l := Nat.pow_pos (by omega)
  have hq_lo : 128 ≤ U / 2 ^ l := by
    exact (Nat.le_div_iff_mul_le hp).mpr hU_lo
  have hq_lt : U / 2 ^ l < 256 := by
    exact (Nat.div_lt_iff_lt_mul hp).mpr hU_hi
  have hq_hi : U / 2 ^ l ≤ 255 := by omega
  refine ⟨⟨hq_lo, hq_hi, ?_, ?_⟩, ?_⟩
  · unfold ef128Bits; omega
  · unfold ef128Bits; omega
  · unfold ef128Bits optpfd128Bits; omega

theorem thm4b_ef128_wins_spread_and_optpfd128_wins_jumps
    (h_ef l q b b_exc e : Nat) :
    (h_ef ≤ 16 → q ≤ 255 → l + 3 ≤ b →
      ef128Bits h_ef l q < optpfd128Bits b b_exc e) ∧
    (h_ef ≤ 16 → q ≤ 255 → b = l + 1 → 8 ≤ b_exc → 16 ≤ e →
      ef128Bits h_ef l q < optpfd128Bits b b_exc e) ∧
    (128 ≤ q → b ≤ l → b_exc ≤ 32 →
      optpfd128Bits b b_exc 1 + (128 * (l - b) + 200) ≤ ef128Bits h_ef l q ∧
      (b + 1 ≤ l → optpfd128Bits b b_exc 1 + 328 ≤ ef128Bits h_ef l q)) := by
  unfold ef128Bits optpfd128Bits
  refine ⟨?_, ?_, ?_⟩
  · intro hh hq hb; omega
  · intro hh hq hb hbe he
    have hmul : 16 * 16 ≤ e * (8 + b_exc) := Nat.mul_le_mul he (by omega)
    omega
  · intro hq hbl hbe
    constructor <;> omega

private theorem corpusSel_conservation :
    ∀ (blocks : List (Nat × Nat)),
      corpusSelBits blocks + corpusEFWinSavings blocks = corpusPFDBits blocks + blocks.length ∧
      corpusSelBits blocks + corpusPFDWinSavings blocks = corpusEFBits blocks + blocks.length
  | [] => by simp [corpusSelBits, corpusEFWinSavings, corpusPFDWinSavings, corpusPFDBits, corpusEFBits]
  | (ef, pfd) :: rest => by
      have ⟨ih1, ih2⟩ := corpusSel_conservation rest
      simp only [corpusSelBits, corpusEFWinSavings, corpusPFDWinSavings, corpusPFDBits, corpusEFBits,
                 List.length_cons]
      by_cases h1 : ef < pfd <;> by_cases h2 : pfd < ef <;> simp [h1, h2] <;> omega

theorem thm4c_one_bit_selector_dominates_both_monolithic_codecs
    (h_ef l q b b_exc e : Nat)
    (blocks : List (Nat × Nat)) :
    (sel128Bits h_ef l q b b_exc e ≤ 1 + ef128Bits h_ef l q ∧
      sel128Bits h_ef l q b b_exc e ≤ 1 + optpfd128Bits b b_exc e) ∧
    (ef128Bits h_ef l q + 2 ≤ optpfd128Bits b b_exc e →
      sel128Bits h_ef l q b b_exc e < optpfd128Bits b b_exc e) ∧
    (optpfd128Bits b b_exc e + 2 ≤ ef128Bits h_ef l q →
      sel128Bits h_ef l q b b_exc e < ef128Bits h_ef l q) ∧
    (corpusSelBits blocks + corpusEFWinSavings blocks = corpusPFDBits blocks + blocks.length ∧
      corpusSelBits blocks + corpusPFDWinSavings blocks = corpusEFBits blocks + blocks.length) ∧
    ((corpusSelBits blocks < corpusPFDBits blocks ↔ blocks.length < corpusEFWinSavings blocks) ∧
      (corpusSelBits blocks < corpusEFBits blocks ↔ blocks.length < corpusPFDWinSavings blocks)) ∧
    (0 < blocks.length →
      (corpusSelBits blocks < corpusPFDBits blocks ↔
        (1 : Rat) < (corpusEFWinSavings blocks : Rat) / (blocks.length : Rat)) ∧
      (corpusSelBits blocks < corpusEFBits blocks ↔
        (1 : Rat) < (corpusPFDWinSavings blocks : Rat) / (blocks.length : Rat))) ∧
    (1 < ((865 : Rat) / 1000) * 8 ∧ 1 < ((130 : Rat) / 1000) * 8) := by
  have ⟨hcons1, hcons2⟩ := corpusSel_conservation blocks
  have hiff1 : corpusSelBits blocks < corpusPFDBits blocks ↔ blocks.length < corpusEFWinSavings blocks := by
    omega
  have hiff2 : corpusSelBits blocks < corpusEFBits blocks ↔ blocks.length < corpusPFDWinSavings blocks := by
    omega
  have havg : 0 < blocks.length →
      (corpusSelBits blocks < corpusPFDBits blocks ↔
        (1 : Rat) < (corpusEFWinSavings blocks : Rat) / (blocks.length : Rat)) ∧
      (corpusSelBits blocks < corpusEFBits blocks ↔
        (1 : Rat) < (corpusPFDWinSavings blocks : Rat) / (blocks.length : Rat)) := by
    intro hlen
    have hlen_pos : (0 : Rat) < (blocks.length : Rat) := rat_natCast_lt hlen
    constructor
    · rw [hiff1, rat_lt_div_iff hlen_pos]
      have h1 : (1 : Rat) * (blocks.length : Rat) = (blocks.length : Rat) := by grind
      rw [h1]
      exact ⟨fun h => rat_natCast_lt h, fun h => by
        by_cases hge : corpusEFWinSavings blocks ≤ blocks.length
        · have := rat_natCast_le hge; grind
        · omega⟩
    · rw [hiff2, rat_lt_div_iff hlen_pos]
      have h1 : (1 : Rat) * (blocks.length : Rat) = (blocks.length : Rat) := by grind
      rw [h1]
      exact ⟨fun h => rat_natCast_lt h, fun h => by
        by_cases hge : corpusPFDWinSavings blocks ≤ blocks.length
        · have := rat_natCast_le hge; grind
        · omega⟩
  unfold sel128Bits
  refine ⟨⟨by omega, by omega⟩, by omega, by omega, ⟨hcons1, hcons2⟩, ⟨hiff1, hiff2⟩, havg, by grind⟩

theorem thm4d_ef128_tight_constant_gap_negctrl :
    128 * 2 ^ 3 ≤ 1920 ∧ 1920 < 256 * 2 ^ 3 ∧ 1920 / 2 ^ 3 = 240 ∧
    optpfd128Bits 4 0 0 = 528 ∧
    ef128Bits 0 3 240 = 752 ∧
    optpfd128Bits 4 0 0 + 224 = ef128Bits 0 3 240 := by
  unfold optpfd128Bits ef128Bits
  decide

/-! ## Section 5: Family 5 Proofs (`CELT` Closed-Form Excess, Layer-1 PLE Neg-Ctrl, & FP32 Ceiling) -/

theorem thm5a_celt_closed_form_excess_one_minus_s_sq
    (s γ : Rat) (hs0 : 0 < s) (hs1 : s < 1) (hγ : 0 < γ)
    (w η : List Rat) (hlen : w.length = η.length)
    (hw : 0 < vnorm2 w) (horth : vdot w η = 0)
    (hη : vnorm2 η = (1 - s * s) * (s * s) * vnorm2 w) :
    let eps : Rat := 1 - s * s
    let w_hat : List Rat := vadd (vscale (1 - eps) w) η
    let w_scaled : List Rat := vscale γ w_hat
    relMseLM eps (1 / s) = 2 * (1 - s) ∧
    relMseLM eps (1 / s) - eps = (1 - s) * (1 - s) ∧
    (1 : Rat) / 4 * (eps * eps) < (1 - s) * (1 - s) ∧
    (1 - s) * (1 - s) < eps * eps ∧
    eps + (1 : Rat) / 4 * (eps * eps) < 2 * (1 - s) ∧
    (2 * (1 - s)) / eps = 2 / (1 + s) ∧
    1 < 2 / (1 + s) ∧ 2 / (1 + s) < 2 ∧
    (vdot w w_scaled * vdot w w_scaled) / (vnorm2 w * vnorm2 w_scaled) = s * s := by
  dsimp only
  have hs_ne : s ≠ 0 := by grind
  have h1ps_pos : 0 < 1 + s := by grind
  have h1ps_ne : 1 + s ≠ 0 := by grind
  have h1ms_pos : 0 < 1 - s := by grind
  have heps_eq : 1 - s * s = (1 - s) * (1 + s) := by grind
  have heps_pos : 0 < 1 - s * s := by rw [heps_eq]; exact rat_mul_pos h1ms_pos h1ps_pos
  have heps_ne : 1 - s * s ≠ 0 := by grind
  have hrel : relMseLM (1 - s * s) (1 / s) = 2 * (1 - s) := by
    unfold relMseLM
    have hinv : (1 / s) * (s * s) = s := by
      have hc := Rat.div_mul_cancel (a := (1 : Rat)) hs_ne
      grind
    have hinv2 : (1 / s) * (1 / s) * (s * s) = 1 := by
      have hc := Rat.div_mul_cancel (a := (1 : Rat)) hs_ne
      grind
    have h1 : 1 - (1 - s * s) = s * s := by grind
    rw [h1]
    have h2 : (1 - (1 / s) * (s * s)) * (1 - (1 / s) * (s * s)) = (1 - s) * (1 - s) := by
      rw [hinv]
    have h3 : (1 / s) * (1 / s) * (1 - s * s) * (s * s) = 1 - s * s := by
      have : (1 / s) * (1 / s) * (1 - s * s) * (s * s) =
          ((1 / s) * (1 / s) * (s * s)) * (1 - s * s) := by grind
      rw [this, hinv2]; grind
    grind
  have hexcess : relMseLM (1 - s * s) (1 / s) - (1 - s * s) = (1 - s) * (1 - s) := by
    rw [hrel]; grind
  have hlo : (1 : Rat) / 4 * ((1 - s * s) * (1 - s * s)) < (1 - s) * (1 - s) := by
    have h1ms2 : 0 < (1 - s) * (1 - s) := rat_mul_pos h1ms_pos h1ms_pos
    have hgap : 0 < 4 - (1 + s) * (1 + s) := by
      have : 4 - (1 + s) * (1 + s) = (1 - s) * (3 + s) := by grind
      rw [this]; exact rat_mul_pos h1ms_pos (by grind)
    have hprod := rat_mul_pos h1ms2 hgap
    grind
  have hhi : (1 - s) * (1 - s) < (1 - s * s) * (1 - s * s) := by
    have h1ms2 : 0 < (1 - s) * (1 - s) := rat_mul_pos h1ms_pos h1ms_pos
    have hgap : 0 < (1 + s) * (1 + s) - 1 := by
      have : (1 + s) * (1 + s) - 1 = s * (2 + s) := by grind
      rw [this]; exact rat_mul_pos hs0 (by grind)
    have hprod := rat_mul_pos h1ms2 hgap
    grind
  have hratio : (2 * (1 - s)) / (1 - s * s) = 2 / (1 + s) := by
    apply (rat_div_eq_iff heps_ne).mpr
    have hc := Rat.div_mul_cancel (a := (2 : Rat)) h1ps_ne
    have : 2 / (1 + s) * (1 - s * s) = (2 / (1 + s) * (1 + s)) * (1 - s) := by grind
    rw [this, hc]
  have hr_gt1 : 1 < 2 / (1 + s) := (rat_lt_div_iff h1ps_pos).mpr (by grind)
  have hr_lt2 : 2 / (1 + s) < 2 := (rat_div_lt_iff h1ps_pos).mpr (by grind)
  -- Cosine invariance
  have hlen_sc : (vscale (1 - (1 - s * s)) w).length = η.length := by
    rw [vscale_length, hlen]
  have hdot_w : vdot w (vscale γ (vadd (vscale (1 - (1 - s * s)) w) η)) = γ * (s * s) * vnorm2 w := by
    rw [vdot_vscale_right, vdot_vadd_right w _ η hlen_sc, vdot_vscale_right, horth]
    change γ * ((1 - (1 - s * s)) * vnorm2 w + 0) = γ * (s * s) * vnorm2 w
    grind
  have hnorm_what : vnorm2 (vadd (vscale (1 - (1 - s * s)) w) η) = (s * s) * vnorm2 w := by
    rw [vnorm2_vadd _ η hlen_sc, vnorm2_vscale, vdot_vscale_left, horth, hη]
    grind
  have hnorm_wsc : vnorm2 (vscale γ (vadd (vscale (1 - (1 - s * s)) w) η)) =
      γ * γ * (s * s) * vnorm2 w := by
    rw [vnorm2_vscale, hnorm_what]; grind
  have hcos :
      (vdot w (vscale γ (vadd (vscale (1 - (1 - s * s)) w) η)) *
        vdot w (vscale γ (vadd (vscale (1 - (1 - s * s)) w) η))) /
      (vnorm2 w * vnorm2 (vscale γ (vadd (vscale (1 - (1 - s * s)) w) η))) = s * s := by
    rw [hdot_w, hnorm_wsc]
    have hden_pos : 0 < vnorm2 w * (γ * γ * (s * s) * vnorm2 w) := by
      have hg2 := rat_mul_pos hγ hγ
      have hs2 := rat_mul_pos hs0 hs0
      have hw2 := rat_mul_pos hw hw
      have := rat_mul_pos (rat_mul_pos hg2 hs2) hw2
      grind
    apply (rat_div_eq_iff (by grind)).mpr
    grind
  exact ⟨hrel, hexcess, hlo, hhi, by grind, hratio, hr_gt1, hr_lt2, hcos⟩

theorem thm5b_layer1_ple_variance_amplification_negctrl
    (s : Rat) (hs0 : 0 < s) (hs1 : s < 1)
    (e η : List Rat) (hlen : e.length = η.length)
    (he : 0 < vnorm2 e) (horth : vdot e η = 0)
    (hη : vnorm2 η = (1 - s * s) * (s * s) * vnorm2 e)
    (m0 m1 m2 m3 : Rat) (hm0 : 0 ≤ m0) (hm1 : 0 ≤ m1) (hm2 : 0 ≤ m2) (hm3 : 0 ≤ m3) :
    let eps : Rat := 1 - s * s
    let e_hat : List Rat := vadd (vscale (1 - eps) e) η
    let M : Rat := rmax4 m0 m1 m2 m3
    vnorm2 (vsub (vscale (1 / s) e_hat) e) - vnorm2 (vsub e_hat e) = (1 - s) * (1 - s) * vnorm2 e ∧
    vnorm2 (vsub e_hat e) < vnorm2 (vsub (vscale (1 / s) e_hat) e) ∧
    vnorm2 (vscale (1 / s) η) / vnorm2 η = 1 / (1 - eps) ∧
    1 < 1 / (1 - eps) ∧
    m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3 ≤ 4 * (M * M) ∧
    ((m0 < M ∨ m1 < M ∨ m2 < M ∨ m3 < M) →
      m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3 < 4 * (M * M)) ∧
    ((4 * (2 * 2) : Rat) / (2 * 2 + 1 * 1 + 1 * 1 + 1 * 1 : Rat) = (16 : Rat) / 7 ∧
      (228 : Rat) / 100 < (16 : Rat) / 7) := by
  dsimp only
  have hs_ne : s ≠ 0 := by grind
  have hs2_pos : 0 < s * s := rat_mul_pos hs0 hs0
  have hs2_ne : s * s ≠ 0 := by grind
  have h1ms_pos : 0 < 1 - s := by grind
  have h1ms2_pos : 0 < (1 - s) * (1 - s) := rat_mul_pos h1ms_pos h1ms_pos
  have heps_pos : 0 < 1 - s * s := by
    have : 1 - s * s = (1 - s) * (1 + s) := by grind
    rw [this]; exact rat_mul_pos h1ms_pos (by grind)
  have hlen_sc : (vscale (1 - (1 - s * s)) e).length = η.length := by
    rw [vscale_length, hlen]
  have hlen_ehat : (vadd (vscale (1 - (1 - s * s)) e) η).length = e.length := by
    rw [vadd_length _ η hlen_sc, vscale_length]
  have hlen_sc2 : (vscale (1 / s) (vadd (vscale (1 - (1 - s * s)) e) η)).length = e.length := by
    rw [vscale_length, hlen_ehat]
  have hdot_ehat : vdot (vadd (vscale (1 - (1 - s * s)) e) η) e = (s * s) * vnorm2 e := by
    rw [vdot_vadd_left _ η e hlen_sc, vdot_vscale_left, vdot_comm η e, horth]
    change (1 - (1 - s * s)) * vnorm2 e + 0 = (s * s) * vnorm2 e
    grind
  have hnorm_ehat : vnorm2 (vadd (vscale (1 - (1 - s * s)) e) η) = (s * s) * vnorm2 e := by
    rw [vnorm2_vadd _ η hlen_sc, vnorm2_vscale, vdot_vscale_left, horth, hη]; grind
  have herr_mmse : vnorm2 (vsub (vadd (vscale (1 - (1 - s * s)) e) η) e) =
      (1 - s * s) * vnorm2 e := by
    rw [vnorm2_vsub _ e hlen_ehat, hnorm_ehat, hdot_ehat]; grind
  have herr_celt : vnorm2 (vsub (vscale (1 / s) (vadd (vscale (1 - (1 - s * s)) e) η)) e) =
      2 * (1 - s) * vnorm2 e := by
    rw [vnorm2_vsub _ e hlen_sc2, vnorm2_vscale, vdot_vscale_left, hnorm_ehat, hdot_ehat]
    have hc := Rat.div_mul_cancel (a := (1 : Rat)) hs_ne
    have h1 : (1 / s) * (1 / s) * ((s * s) * vnorm2 e) = vnorm2 e := by
      have : (1 / s) * (1 / s) * ((s * s) * vnorm2 e) =
          (((1 / s) * s) * ((1 / s) * s)) * vnorm2 e := by grind
      rw [this, hc]; grind
    have h2 : (1 / s) * ((s * s) * vnorm2 e) = s * vnorm2 e := by
      have : (1 / s) * ((s * s) * vnorm2 e) = ((1 / s) * s) * (s * vnorm2 e) := by grind
      rw [this, hc]; grind
    rw [h1, h2]; grind
  have hdiff :
      vnorm2 (vsub (vscale (1 / s) (vadd (vscale (1 - (1 - s * s)) e) η)) e) -
      vnorm2 (vsub (vadd (vscale (1 - (1 - s * s)) e) η) e) =
      (1 - s) * (1 - s) * vnorm2 e := by
    rw [herr_celt, herr_mmse]; grind
  have hstrict : vnorm2 (vsub (vadd (vscale (1 - (1 - s * s)) e) η) e) <
      vnorm2 (vsub (vscale (1 / s) (vadd (vscale (1 - (1 - s * s)) e) η)) e) := by
    have hpos := rat_mul_pos h1ms2_pos he
    grind
  have hη_pos : 0 < vnorm2 η := by
    rw [hη]; exact rat_mul_pos (rat_mul_pos heps_pos hs2_pos) he
  have hη_ne : vnorm2 η ≠ 0 := by grind
  have hnoise_amp : vnorm2 (vscale (1 / s) η) / vnorm2 η = 1 / (1 - (1 - s * s)) := by
    rw [vnorm2_vscale]
    have h1 : 1 - (1 - s * s) = s * s := by grind
    rw [h1]
    apply (rat_div_eq_iff hη_ne).mpr
    have hc1 := Rat.div_mul_cancel (a := (1 : Rat)) hs_ne
    have hinv : (1 / s) * (1 / s) = 1 / (s * s) := by
      apply ((rat_div_eq_iff hs2_ne).mpr ?_).symm
      have : (1 / s) * (1 / s) * (s * s) = ((1 / s) * s) * ((1 / s) * s) := by grind
      rw [this, hc1]; grind
    rw [hinv]
  have hamp_gt1 : 1 < 1 / (1 - (1 - s * s)) := by
    have h1 : 1 - (1 - s * s) = s * s := by grind
    rw [h1, rat_lt_div_iff hs2_pos]
    grind
  -- Max-of-4 sub-block squared amplification
  have hM0 : m0 ≤ rmax4 m0 m1 m2 m3 := by unfold rmax4 rmax; split <;> split <;> split <;> grind
  have hM1 : m1 ≤ rmax4 m0 m1 m2 m3 := by unfold rmax4 rmax; split <;> split <;> split <;> grind
  have hM2 : m2 ≤ rmax4 m0 m1 m2 m3 := by unfold rmax4 rmax; split <;> split <;> split <;> grind
  have hM3 : m3 ≤ rmax4 m0 m1 m2 m3 := by unfold rmax4 rmax; split <;> split <;> split <;> grind
  have hMnn : 0 ≤ rmax4 m0 m1 m2 m3 := by grind
  have hsq_le : ∀ {x : Rat}, 0 ≤ x → x ≤ rmax4 m0 m1 m2 m3 →
      x * x ≤ rmax4 m0 m1 m2 m3 * rmax4 m0 m1 m2 m3 := by
    intro x hx hxm
    have := Rat.mul_nonneg (by grind : 0 ≤ rmax4 m0 m1 m2 m3 - x) (by grind : 0 ≤ rmax4 m0 m1 m2 m3 + x)
    grind
  have hsq_lt : ∀ {x : Rat}, 0 ≤ x → x < rmax4 m0 m1 m2 m3 →
      x * x < rmax4 m0 m1 m2 m3 * rmax4 m0 m1 m2 m3 := by
    intro x hx hxm
    have := rat_mul_pos (by grind : 0 < rmax4 m0 m1 m2 m3 - x) (by grind : 0 < rmax4 m0 m1 m2 m3 + x)
    grind
  have hs0_le := hsq_le hm0 hM0
  have hs1_le := hsq_le hm1 hM1
  have hs2_le := hsq_le hm2 hM2
  have hs3_le := hsq_le hm3 hM3
  refine ⟨hdiff, hstrict, hnoise_amp, hamp_gt1, by grind, ?_, by grind, by grind⟩
  intro hlt
  rcases hlt with h0 | h1 | h2 | h3
  · have := hsq_lt hm0 h0; grind
  · have := hsq_lt hm1 h1; grind
  · have := hsq_lt hm2 h2; grind
  · have := hsq_lt hm3 h3; grind

theorem thm5c_fp32_exponent_only_compression_cap
    (b_exp c_esc eps : Rat) (hb : 0 ≤ b_exp) (hc : 0 ≤ c_esc) (heps : 0 ≤ eps) :
    (32 : Rat) / fp32ExpOnlyBits 4 c_esc eps ≤ (8 : Rat) / 7 ∧
    (32 : Rat) / fp32ExpOnlyBits 4 0 0 = (8 : Rat) / 7 ∧
    (8 : Rat) / 7 < (1143 : Rat) / 1000 ∧
    (32 : Rat) / fp32ExpOnlyBits 3 c_esc eps ≤ (32 : Rat) / 27 ∧
    (32 : Rat) / 27 < (6 : Rat) / 5 ∧
    (32 : Rat) / fp32ExpOnlyBits 0 c_esc eps ≤ (4 : Rat) / 3 ∧
    ((6 : Rat) / 5 ≤ (32 : Rat) / fp32ExpOnlyBits b_exp c_esc eps ↔
      b_exp + c_esc * eps ≤ (8 : Rat) / 3) ∧
    (16 : Rat) / bf16ExpOnlyBits 4 0 0 = (4 : Rat) / 3 ∧
    (32 : Rat) / ((17 : Rat) / 2) = (64 : Rat) / 17 ∧
    ((329 : Rat) / 100) * ((8 : Rat) / 7) < (64 : Rat) / 17 := by
  have hprod : 0 ≤ c_esc * eps := Rat.mul_nonneg hc heps
  refine ⟨?_, by unfold fp32ExpOnlyBits; grind, by grind, ?_, by grind, ?_, ?_,
          by unfold bf16ExpOnlyBits; grind, by grind, by grind⟩
  · unfold fp32ExpOnlyBits
    rw [rat_div_le_iff (by grind : 0 < 24 + 4 + c_esc * eps)]; grind
  · unfold fp32ExpOnlyBits
    rw [rat_div_le_iff (by grind : 0 < 24 + 3 + c_esc * eps)]; grind
  · unfold fp32ExpOnlyBits
    rw [rat_div_le_iff (by grind : 0 < 24 + 0 + c_esc * eps)]; grind
  · unfold fp32ExpOnlyBits
    rw [rat_le_div_iff (by grind : 0 < 24 + b_exp + c_esc * eps)]; grind

/-! ## Section 6: Family 6 Proofs (1-Pass Odd-`r` Orthogonal Rotations & Paley `H_12`) -/

theorem thm6a_paley_h12_exact_orthogonality_and_flatness :
    (∀ i j : Fin 12, paleyH12Int i j * paleyH12Int i j = 1) ∧
    (∀ i j : Fin 12,
      sumFinInt (fun k => paleyH12Int i k * paleyH12Int j k) = if i = j then 12 else 0) ∧
    (∀ i j : Fin 12,
      sumFinInt (fun k => paleyH12Int k i * paleyH12Int k j) = if i = j then 12 else 0) ∧
    (∀ b : Fin 12, matCol4Norm paleyH12Sq b = (1 : Rat) / 12 ∧
      (12 : Rat) * matCol4Norm paleyH12Sq b = 1) := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  intro b
  unfold matCol4Norm paleyH12Sq
  rw [sumFin_const]
  have h12 : ((12 : Nat) : Rat) = 12 := rfl
  rw [h12]; grind

private theorem rademacherMean4Aux_closed (cs : List Rat) :
    ∀ (acc : Rat),
      rademacherMean4Aux acc cs =
        acc * acc * acc * acc + 6 * (acc * acc) * vnorm2 cs +
        3 * (vnorm2 cs * vnorm2 cs) - 2 * vsum4 cs := by
  induction cs with
  | nil =>
      intro acc
      simp [rademacherMean4Aux, vnorm2, vdot, vsum4]; grind
  | cons c rest ih =>
      intro acc
      simp only [rademacherMean4Aux, vnorm2, vdot, vsum4]
      rw [ih (acc + c), ih (acc - c)]
      unfold vnorm2
      grind

private theorem vnorm2_listOfFinAux {n : Nat} (f : Fin n → Rat) :
    ∀ (k : Nat) (hk : k ≤ n),
      vnorm2 (listOfFinAux f k hk) =
        sumRange (fun i => if h : i < n then f ⟨i, h⟩ * f ⟨i, h⟩ else 0) k
  | 0, _ => by simp [listOfFinAux, vnorm2, vdot, sumRange]
  | k + 1, hk => by
      have hk' : k < n := Nat.lt_of_succ_le hk
      simp only [listOfFinAux, vnorm2_append, sumRange, hk', dite_true]
      rw [vnorm2_listOfFinAux f k (Nat.le_of_succ_le hk)]
      simp [vnorm2, vdot]; grind

private theorem vnorm2_listOfFin {n : Nat} (f : Fin n → Rat) :
    vnorm2 (listOfFin f) = sumFin (fun i => f i * f i) := by
  unfold listOfFin sumFin
  exact vnorm2_listOfFinAux f n (Nat.le_refl n)

private theorem vsum4_listOfFinAux {n : Nat} (f : Fin n → Rat) :
    ∀ (k : Nat) (hk : k ≤ n),
      vsum4 (listOfFinAux f k hk) =
        sumRange (fun i => if h : i < n then f ⟨i, h⟩ * f ⟨i, h⟩ * f ⟨i, h⟩ * f ⟨i, h⟩ else 0) k
  | 0, _ => by simp [listOfFinAux, vsum4, sumRange]
  | k + 1, hk => by
      have hk' : k < n := Nat.lt_of_succ_le hk
      simp only [listOfFinAux, vsum4_append, sumRange, hk', dite_true]
      rw [vsum4_listOfFinAux f k (Nat.le_of_succ_le hk)]
      simp [vsum4]; grind

private theorem vsum4_listOfFin {n : Nat} (f : Fin n → Rat) :
    vsum4 (listOfFin f) = sumFin (fun i => f i * f i * f i * f i) := by
  unfold listOfFin sumFin
  exact vsum4_listOfFinAux f n (Nat.le_refl n)

private theorem vnorm2_flatten_listOfFinAux {n : Nat} (f : Fin n → List Rat) :
    ∀ (k : Nat) (hk : k ≤ n),
      vnorm2 (listOfFinAux f k hk).flatten =
        sumRange (fun i => if h : i < n then vnorm2 (f ⟨i, h⟩) else 0) k
  | 0, _ => by simp [listOfFinAux, vnorm2, vdot, sumRange]
  | k + 1, hk => by
      have hk' : k < n := Nat.lt_of_succ_le hk
      simp only [listOfFinAux, List.flatten_append, vnorm2_append, sumRange, hk', dite_true]
      rw [vnorm2_flatten_listOfFinAux f k (Nat.le_of_succ_le hk)]
      simp [List.flatten]

private theorem vnorm2_flatten_listOfFin {n : Nat} (f : Fin n → List Rat) :
    vnorm2 (listOfFin f).flatten = sumFin (fun i => vnorm2 (f i)) := by
  unfold listOfFin sumFin
  exact vnorm2_flatten_listOfFinAux f n (Nat.le_refl n)

private theorem vsum4_flatten_listOfFinAux {n : Nat} (f : Fin n → List Rat) :
    ∀ (k : Nat) (hk : k ≤ n),
      vsum4 (listOfFinAux f k hk).flatten =
        sumRange (fun i => if h : i < n then vsum4 (f ⟨i, h⟩) else 0) k
  | 0, _ => by simp [listOfFinAux, vsum4, sumRange]
  | k + 1, hk => by
      have hk' : k < n := Nat.lt_of_succ_le hk
      simp only [listOfFinAux, List.flatten_append, vsum4_append, sumRange, hk', dite_true]
      rw [vsum4_flatten_listOfFinAux f k (Nat.le_of_succ_le hk)]
      simp [List.flatten]

private theorem vsum4_flatten_listOfFin {n : Nat} (f : Fin n → List Rat) :
    vsum4 (listOfFin f).flatten = sumFin (fun i => vsum4 (f i)) := by
  unfold listOfFin sumFin
  exact vsum4_flatten_listOfFinAux f n (Nat.le_refl n)

private theorem sumRange_delta (i : Nat) (f : Nat → Rat) :
    ∀ k : Nat, sumRange (fun j => if i = j then f j else 0) k = if i < k then f i else 0
  | 0 => by simp [sumRange]
  | k + 1 => by
      simp only [sumRange, sumRange_delta i f k]
      by_cases hi : i < k
      · have hne : i ≠ k := by omega
        have hlt : i < k + 1 := by omega
        simp [hi, hne, hlt]; grind
      · by_cases heq : i = k
        · subst heq
          have hlt : i < i + 1 := by omega
          simp [hi, hlt]; grind
        · have hlt : ¬ (i < k + 1) := by omega
          simp [hi, heq, hlt]; grind

private theorem sumFin_delta_eq {m : Nat} (i : Fin m) (f : Fin m → Rat) :
    sumFin (fun j : Fin m => (if i = j then (1 : Rat) else 0) * f j) = f i := by
  unfold sumFin
  have hcongr :
      sumRange (fun j => if h : j < m then (if i = ⟨j, h⟩ then (1 : Rat) else 0) * f ⟨j, h⟩ else 0) m =
      sumRange (fun j => if i.val = j then (if h : j < m then f ⟨j, h⟩ else 0) else 0) m := by
    apply sumRange_congr; intro j hj
    by_cases heq : i.val = j
    · have hfeq : i = ⟨j, hj⟩ := Fin.ext heq
      simp [hj, hfeq]
    · have hfne : i ≠ ⟨j, hj⟩ := fun h => heq (congrArg Fin.val h)
      simp [hj, heq, hfne]
  rw [hcongr, sumRange_delta i.val (fun j => if h : j < m then f ⟨j, h⟩ else 0) m]
  simp [i.isLt]

private theorem sumFin_mul_sumFin {m : Nat} (f g : Fin m → Rat) :
    sumFin f * sumFin g = sumFin (fun i => sumFin (fun j => f i * g j)) := by
  have h1 : sumFin f * sumFin g = sumFin (fun i => f i * sumFin g) := by
    rw [sumFin_mul_right]
  rw [h1]
  apply sumFin_congr; intro i
  rw [sumFin_mul_left]

theorem thm6b_exact_rademacher_4th_moment_master_identity
    (cs : List Rat)
    {r n : Nat} (hn : 0 < n)
    (Q_num : Fin r → Fin r → Rat) (sqQ : Rat)
    (H_int : Fin n → Fin n → Int)
    (hH : ∀ u v : Fin n, H_int u v * H_int u v = 1)
    (x : Fin r → Fin n → Rat) :
    let Qsq : Fin r → Fin r → Rat := fun a b => sqQ * (Q_num a b * Q_num a b)
    let E : Fin r → Rat := fun b => sumFin (fun v => x b v * x b v)
    let F : Fin r → Rat := fun b => sumFin (fun v => x b v * x b v * x b v * x b v)
    rademacherMean4 cs = 3 * (vnorm2 cs * vnorm2 cs) - 2 * vsum4 cs ∧
    ((r * n : Nat) : Rat) *
      sumFin (fun a => sumFin (fun u =>
        (sqQ / (n : Rat)) * (sqQ / (n : Rat)) *
          rademacherMean4 (factorizedRowCoeffs Q_num H_int x a u))) =
      factorizedKurtosis Qsq E F ∧
    (∀ (S : Fin r → Fin n → Int), (∀ b v, S b v * S b v = 1) →
      (∀ b1 b2 : Fin r, sqQ * sumFin (fun a => Q_num a b1 * Q_num a b2) = if b1 = b2 then 1 else 0) →
      (∀ v1 v2 : Fin n, sumFin (fun u => (H_int u v1 : Rat) * (H_int u v2 : Rat)) =
        if v1 = v2 then (n : Rat) else 0) →
      sumFin (fun a => sumFin (fun u =>
        (sqQ / (n : Rat)) *
          (factorizedUnnormApply Q_num H_int S x a u * factorizedUnnormApply Q_num H_int S x a u))) =
        sumFin (fun b => sumFin (fun v => x b v * x b v))) := by
  have hrad : ∀ l : List Rat, rademacherMean4 l = 3 * (vnorm2 l * vnorm2 l) - 2 * vsum4 l := by
    intro l
    unfold rademacherMean4
    rw [rademacherMean4Aux_closed]
    grind
  have hn_pos : (0 : Rat) < (n : Rat) := rat_natCast_lt hn
  have hn_ne : (n : Rat) ≠ 0 := by grind
  have hH_rat : ∀ u v : Fin n, (H_int u v : Rat) * (H_int u v : Rat) = 1 := by
    intro u v
    have h1 := hH u v
    have h2 : ((H_int u v * H_int u v : Int) : Rat) = 1 := by rw [h1]; rfl
    simpa [Rat.intCast_mul] using h2
  have hkurt :
      ((r * n : Nat) : Rat) *
        sumFin (fun a => sumFin (fun u =>
          (sqQ / (n : Rat)) * (sqQ / (n : Rat)) *
            rademacherMean4 (factorizedRowCoeffs Q_num H_int x a u))) =
        factorizedKurtosis (fun a b => sqQ * (Q_num a b * Q_num a b))
          (fun b => sumFin (fun v => x b v * x b v))
          (fun b => sumFin (fun v => x b v * x b v * x b v * x b v)) := by
    have hrow_vnorm2 : ∀ (a : Fin r) (u : Fin n),
        vnorm2 (factorizedRowCoeffs Q_num H_int x a u) =
          sumFin (fun b => (Q_num a b * Q_num a b) * sumFin (fun v => x b v * x b v)) := by
      intro a u
      unfold factorizedRowCoeffs
      rw [vnorm2_flatten_listOfFin]
      apply sumFin_congr; intro b
      rw [vnorm2_listOfFin, ← sumFin_mul_left]
      apply sumFin_congr; intro v
      have hhv := hH_rat u v
      have : (Q_num a b * (H_int u v : Rat) * x b v) * (Q_num a b * (H_int u v : Rat) * x b v) =
          (Q_num a b * Q_num a b) * ((H_int u v : Rat) * (H_int u v : Rat)) * (x b v * x b v) := by
        grind
      rw [this, hhv]; grind
    have hrow_vsum4 : ∀ (a : Fin r) (u : Fin n),
        vsum4 (factorizedRowCoeffs Q_num H_int x a u) =
          sumFin (fun b => (Q_num a b * Q_num a b * (Q_num a b * Q_num a b)) *
            sumFin (fun v => x b v * x b v * x b v * x b v)) := by
      intro a u
      unfold factorizedRowCoeffs
      rw [vsum4_flatten_listOfFin]
      apply sumFin_congr; intro b
      rw [vsum4_listOfFin, ← sumFin_mul_left]
      apply sumFin_congr; intro v
      have hhv := hH_rat u v
      have hhv4 : ((H_int u v : Rat) * (H_int u v : Rat)) * ((H_int u v : Rat) * (H_int u v : Rat)) = 1 := by
        rw [hhv]; grind
      have : (Q_num a b * (H_int u v : Rat) * x b v) * (Q_num a b * (H_int u v : Rat) * x b v) *
          (Q_num a b * (H_int u v : Rat) * x b v) * (Q_num a b * (H_int u v : Rat) * x b v) =
          (Q_num a b * Q_num a b * (Q_num a b * Q_num a b)) *
          (((H_int u v : Rat) * (H_int u v : Rat)) * ((H_int u v : Rat) * (H_int u v : Rat))) *
          (x b v * x b v * x b v * x b v) := by grind
      rw [this, hhv4]; grind
    have hinner : ∀ a : Fin r,
        sumFin (fun u : Fin n =>
          (sqQ / (n : Rat)) * (sqQ / (n : Rat)) *
            rademacherMean4 (factorizedRowCoeffs Q_num H_int x a u)) =
        (1 / (n : Rat)) *
          (3 * (sumFin (fun b => sqQ * (Q_num a b * Q_num a b) * sumFin (fun v => x b v * x b v)) *
                sumFin (fun b => sqQ * (Q_num a b * Q_num a b) * sumFin (fun v => x b v * x b v))) -
           2 * sumFin (fun b =>
                (sqQ * (Q_num a b * Q_num a b)) * (sqQ * (Q_num a b * Q_num a b)) *
                  sumFin (fun v => x b v * x b v * x b v * x b v))) := by
      intro a
      have hconst : ∀ u : Fin n,
          (sqQ / (n : Rat)) * (sqQ / (n : Rat)) *
            rademacherMean4 (factorizedRowCoeffs Q_num H_int x a u) =
          (1 / ((n : Rat) * (n : Rat))) *
            (3 * (sumFin (fun b => sqQ * (Q_num a b * Q_num a b) * sumFin (fun v => x b v * x b v)) *
                  sumFin (fun b => sqQ * (Q_num a b * Q_num a b) * sumFin (fun v => x b v * x b v))) -
             2 * sumFin (fun b =>
                  (sqQ * (Q_num a b * Q_num a b)) * (sqQ * (Q_num a b * Q_num a b)) *
                    sumFin (fun v => x b v * x b v * x b v * x b v))) := by
        intro u
        rw [hrad, hrow_vnorm2 a u, hrow_vsum4 a u]
        have hpull1 :
            sumFin (fun b => sqQ * (Q_num a b * Q_num a b) * sumFin (fun v => x b v * x b v)) =
            sqQ * sumFin (fun b => (Q_num a b * Q_num a b) * sumFin (fun v => x b v * x b v)) := by
          rw [← sumFin_mul_left]
          apply sumFin_congr; intro b; grind
        have hpull2 :
            sumFin (fun b =>
              (sqQ * (Q_num a b * Q_num a b)) * (sqQ * (Q_num a b * Q_num a b)) *
                sumFin (fun v => x b v * x b v * x b v * x b v)) =
            (sqQ * sqQ) * sumFin (fun b =>
              (Q_num a b * Q_num a b * (Q_num a b * Q_num a b)) *
                sumFin (fun v => x b v * x b v * x b v * x b v)) := by
          rw [← sumFin_mul_left]
          apply sumFin_congr; intro b; grind
        rw [hpull1, hpull2]
        have hdiv_sq : (sqQ / (n : Rat)) * (sqQ / (n : Rat)) =
            (1 / ((n : Rat) * (n : Rat))) * (sqQ * sqQ) := by
          have hn2_ne : (n : Rat) * (n : Rat) ≠ 0 := by
            have := rat_mul_pos hn_pos hn_pos; grind
          have hc1 := Rat.div_mul_cancel (a := sqQ) hn_ne
          have hc2 := Rat.div_mul_cancel (a := (1 : Rat)) hn2_ne
          have : ((sqQ / (n : Rat)) * (sqQ / (n : Rat))) * ((n : Rat) * (n : Rat)) =
              ((1 / ((n : Rat) * (n : Rat))) * (sqQ * sqQ)) * ((n : Rat) * (n : Rat)) := by
            have hL : ((sqQ / (n : Rat)) * (sqQ / (n : Rat))) * ((n : Rat) * (n : Rat)) =
                ((sqQ / (n : Rat)) * (n : Rat)) * ((sqQ / (n : Rat)) * (n : Rat)) := by grind
            have hR : ((1 / ((n : Rat) * (n : Rat))) * (sqQ * sqQ)) * ((n : Rat) * (n : Rat)) =
                ((1 / ((n : Rat) * (n : Rat))) * ((n : Rat) * (n : Rat))) * (sqQ * sqQ) := by grind
            rw [hL, hR, hc1, hc2]; grind
          grind
        rw [hdiv_sq]; grind
      rw [sumFin_congr hconst, sumFin_const]
      have hn2_ne : (n : Rat) * (n : Rat) ≠ 0 := by
        have := rat_mul_pos hn_pos hn_pos; grind
      have hsimp : (n : Rat) * (1 / ((n : Rat) * (n : Rat))) = 1 / (n : Rat) := by
        symm
        apply (rat_div_eq_iff hn_ne).mpr
        have hc := Rat.div_mul_cancel (a := (1 : Rat)) hn2_ne
        have : (n : Rat) * (1 / ((n : Rat) * (n : Rat))) * (n : Rat) =
            (1 / ((n : Rat) * (n : Rat))) * ((n : Rat) * (n : Rat)) := by grind
        rw [this, hc]
      grind
    rw [sumFin_congr hinner, sumFin_mul_left]
    have hcancel_n : ((r * n : Nat) : Rat) * (1 / (n : Rat)) = (r : Rat) := by
      have hcast : ((r * n : Nat) : Rat) = (r : Rat) * (n : Rat) := by simp [Rat.natCast_mul]
      rw [hcast]
      have hc := Rat.div_mul_cancel (a := (1 : Rat)) hn_ne
      have : (r : Rat) * (n : Rat) * (1 / (n : Rat)) = (r : Rat) * ((1 / (n : Rat)) * (n : Rat)) := by grind
      rw [this, hc]; grind
    have hfactor :
        ((r * n : Nat) : Rat) * ((1 / (n : Rat)) *
          sumFin (fun a =>
            3 * (sumFin (fun b => sqQ * (Q_num a b * Q_num a b) * sumFin (fun v => x b v * x b v)) *
                 sumFin (fun b => sqQ * (Q_num a b * Q_num a b) * sumFin (fun v => x b v * x b v))) -
            2 * sumFin (fun b =>
                 (sqQ * (Q_num a b * Q_num a b)) * (sqQ * (Q_num a b * Q_num a b)) *
                   sumFin (fun v => x b v * x b v * x b v * x b v)))) =
        (r : Rat) *
          sumFin (fun a =>
            3 * (sumFin (fun b => sqQ * (Q_num a b * Q_num a b) * sumFin (fun v => x b v * x b v)) *
                 sumFin (fun b => sqQ * (Q_num a b * Q_num a b) * sumFin (fun v => x b v * x b v))) -
            2 * sumFin (fun b =>
                 (sqQ * (Q_num a b * Q_num a b)) * (sqQ * (Q_num a b * Q_num a b)) *
                   sumFin (fun v => x b v * x b v * x b v * x b v))) := by
      rw [← hcancel_n]; grind
    rw [hfactor]
    have hsplit :
        sumFin (fun a =>
          3 * (sumFin (fun b => sqQ * (Q_num a b * Q_num a b) * sumFin (fun v => x b v * x b v)) *
               sumFin (fun b => sqQ * (Q_num a b * Q_num a b) * sumFin (fun v => x b v * x b v))) -
          2 * sumFin (fun b =>
               (sqQ * (Q_num a b * Q_num a b)) * (sqQ * (Q_num a b * Q_num a b)) *
                 sumFin (fun v => x b v * x b v * x b v * x b v))) =
        3 * sumFin (fun a =>
              sumFin (fun b => sqQ * (Q_num a b * Q_num a b) * sumFin (fun v => x b v * x b v)) *
              sumFin (fun b => sqQ * (Q_num a b * Q_num a b) * sumFin (fun v => x b v * x b v))) -
        2 * sumFin (fun b =>
              matCol4Norm (fun a b => sqQ * (Q_num a b * Q_num a b)) b *
                sumFin (fun v => x b v * x b v * x b v * x b v)) := by
      have hadd_neg : ∀ (f g : Fin r → Rat), sumFin (fun a => f a - g a) = sumFin f - sumFin g := by
        intro f g
        have h1 : sumFin (fun a => f a - g a) = sumFin (fun a => f a + (-1) * g a) := by
          apply sumFin_congr; intro a; grind
        rw [h1, sumFin_add, sumFin_mul_left]; grind
      rw [hadd_neg, sumFin_mul_left, sumFin_mul_left]
      have hswap :
          sumFin (fun a => sumFin (fun b =>
            (sqQ * (Q_num a b * Q_num a b)) * (sqQ * (Q_num a b * Q_num a b)) *
              sumFin (fun v => x b v * x b v * x b v * x b v))) =
          sumFin (fun b =>
            matCol4Norm (fun a b => sqQ * (Q_num a b * Q_num a b)) b *
              sumFin (fun v => x b v * x b v * x b v * x b v)) := by
        rw [sumFin_swap]
        apply sumFin_congr; intro b
        unfold matCol4Norm
        rw [sumFin_mul_right]
      rw [hswap]
    rw [hsplit]
    unfold factorizedKurtosis
    grind
  -- Stage-factored Kronecker l2 isometry
  have hisom :
      ∀ (S : Fin r → Fin n → Int), (∀ b v, S b v * S b v = 1) →
        (∀ b1 b2 : Fin r, sqQ * sumFin (fun a => Q_num a b1 * Q_num a b2) = if b1 = b2 then 1 else 0) →
        (∀ v1 v2 : Fin n, sumFin (fun u => (H_int u v1 : Rat) * (H_int u v2 : Rat)) =
          if v1 = v2 then (n : Rat) else 0) →
        sumFin (fun a => sumFin (fun u =>
          (sqQ / (n : Rat)) *
            (factorizedUnnormApply Q_num H_int S x a u * factorizedUnnormApply Q_num H_int S x a u))) =
          sumFin (fun b => sumFin (fun v => x b v * x b v)) := by
    intro S hS hQorth hHorth
    have hS_rat : ∀ b v, (S b v : Rat) * (S b v : Rat) = 1 := by
      intro b v
      have h1 := hS b v
      have h2 : ((S b v * S b v : Int) : Rat) = 1 := by rw [h1]; rfl
      simpa [Rat.intCast_mul] using h2
    let z : Fin r → Fin n → Rat := fun b v => (S b v : Rat) * x b v
    let g : Fin n → Fin r → Rat := fun u b => sumFin (fun v => (H_int u v : Rat) * z b v)
    have hfactor_app : ∀ (a : Fin r) (u : Fin n),
        factorizedUnnormApply Q_num H_int S x a u = sumFin (fun b => Q_num a b * g u b) := by
      intro a u
      unfold factorizedUnnormApply
      apply sumFin_congr; intro b
      dsimp only [g, z]
      rw [← sumFin_mul_left]
      apply sumFin_congr; intro v; grind
    -- Swap outer (a, u) -> (u, a), pull out (1 / n) and sqQ
    rw [sumFin_swap]
    have hstage1 : ∀ u : Fin n,
        sumFin (fun a : Fin r =>
          (sqQ / (n : Rat)) *
            (factorizedUnnormApply Q_num H_int S x a u * factorizedUnnormApply Q_num H_int S x a u)) =
        (1 / (n : Rat)) * sumFin (fun b : Fin r => g u b * g u b) := by
      intro u
      have hpull :
          sumFin (fun a : Fin r =>
            (sqQ / (n : Rat)) *
              (factorizedUnnormApply Q_num H_int S x a u * factorizedUnnormApply Q_num H_int S x a u)) =
          (1 / (n : Rat)) * (sqQ * sumFin (fun a : Fin r =>
            sumFin (fun b => Q_num a b * g u b) * sumFin (fun b => Q_num a b * g u b))) := by
        rw [← sumFin_mul_left, ← sumFin_mul_left]
        apply sumFin_congr; intro a
        rw [hfactor_app a u]
        have hdiv : sqQ / (n : Rat) = (1 / (n : Rat)) * sqQ := by
          apply (rat_div_eq_iff hn_ne).mpr
          have hc := Rat.div_mul_cancel (a := (1 : Rat)) hn_ne
          have : (1 / (n : Rat)) * sqQ * (n : Rat) = ((1 / (n : Rat)) * (n : Rat)) * sqQ := by grind
          rw [this, hc]; grind
        rw [hdiv]; grind
      rw [hpull]
      congr 1
      have hexp :
          sumFin (fun a : Fin r =>
            sumFin (fun b => Q_num a b * g u b) * sumFin (fun b => Q_num a b * g u b)) =
          sumFin (fun b1 : Fin r => sumFin (fun b2 : Fin r =>
            sumFin (fun a : Fin r => Q_num a b1 * Q_num a b2) * (g u b1 * g u b2))) := by
        have h1 : ∀ a : Fin r,
            sumFin (fun b => Q_num a b * g u b) * sumFin (fun b => Q_num a b * g u b) =
            sumFin (fun b1 : Fin r => sumFin (fun b2 : Fin r =>
              (Q_num a b1 * Q_num a b2) * (g u b1 * g u b2))) := by
          intro a
          rw [sumFin_mul_sumFin]
          apply sumFin_congr; intro b1
          apply sumFin_congr; intro b2; grind
        rw [sumFin_congr h1, sumFin_swap]
        apply sumFin_congr; intro b1
        rw [sumFin_swap]
        apply sumFin_congr; intro b2
        rw [sumFin_mul_right]
      rw [hexp, ← sumFin_mul_left]
      apply sumFin_congr; intro b1
      rw [← sumFin_mul_left]
      have hcol :
          sumFin (fun b2 : Fin r =>
            sqQ * (sumFin (fun a : Fin r => Q_num a b1 * Q_num a b2) * (g u b1 * g u b2))) =
          sumFin (fun b2 : Fin r => (if b1 = b2 then (1 : Rat) else 0) * (g u b1 * g u b2)) := by
        apply sumFin_congr; intro b2
        rw [← hQorth b1 b2]; grind
      rw [hcol, sumFin_delta_eq b1 (fun b2 => g u b1 * g u b2)]
    rw [sumFin_congr hstage1, sumFin_mul_left, sumFin_swap]
    have hstage2 : ∀ b : Fin r,
        sumFin (fun u : Fin n => g u b * g u b) = (n : Rat) * sumFin (fun v : Fin n => x b v * x b v) := by
      intro b
      have hexp :
          sumFin (fun u : Fin n => g u b * g u b) =
          sumFin (fun v1 : Fin n => sumFin (fun v2 : Fin n =>
            sumFin (fun u : Fin n => (H_int u v1 : Rat) * (H_int u v2 : Rat)) * (z b v1 * z b v2))) := by
        have h1 : ∀ u : Fin n, g u b * g u b =
            sumFin (fun v1 : Fin n => sumFin (fun v2 : Fin n =>
              ((H_int u v1 : Rat) * (H_int u v2 : Rat)) * (z b v1 * z b v2))) := by
          intro u
          dsimp only [g]
          rw [sumFin_mul_sumFin]
          apply sumFin_congr; intro v1
          apply sumFin_congr; intro v2; grind
        rw [sumFin_congr h1, sumFin_swap]
        apply sumFin_congr; intro v1
        rw [sumFin_swap]
        apply sumFin_congr; intro v2
        rw [sumFin_mul_right]
      rw [hexp, ← sumFin_mul_left]
      apply sumFin_congr; intro v1
      have hcol :
          sumFin (fun v2 : Fin n =>
            sumFin (fun u : Fin n => (H_int u v1 : Rat) * (H_int u v2 : Rat)) * (z b v1 * z b v2)) =
          (n : Rat) * sumFin (fun v2 : Fin n => (if v1 = v2 then (1 : Rat) else 0) * (z b v1 * z b v2)) := by
        rw [← sumFin_mul_left]
        apply sumFin_congr; intro v2
        rw [hHorth v1 v2]
        split <;> grind
      rw [hcol, sumFin_delta_eq v1 (fun v2 => z b v1 * z b v2)]
      dsimp only [z]
      have hsv := hS_rat b v1
      have hz2 : ((S b v1 : Rat) * x b v1) * ((S b v1 : Rat) * x b v1) = x b v1 * x b v1 := by
        have : ((S b v1 : Rat) * x b v1) * ((S b v1 : Rat) * x b v1) =
            ((S b v1 : Rat) * (S b v1 : Rat)) * (x b v1 * x b v1) := by grind
        rw [this, hsv]; grind
      rw [hz2]
    rw [sumFin_congr hstage2, sumFin_mul_left]
    have hc := Rat.div_mul_cancel (a := (1 : Rat)) hn_ne
    have : (1 / (n : Rat)) * ((n : Rat) * sumFin (fun b => sumFin (fun v => x b v * x b v))) =
        ((1 / (n : Rat)) * (n : Rat)) * sumFin (fun b => sumFin (fun v => x b v * x b v)) := by grind
    rw [this, hc]; grind
  exact ⟨hrad cs, hkurt, hisom⟩

private theorem cauchy_schwarz_supp_sq :
    ∀ (xs : List Rat), vnorm2 xs * vnorm2 xs ≤ (vsuppCount xs : Rat) * vsum4 xs
  | [] => by simp [vnorm2, vdot, vsuppCount, vsum4]
  | x :: xs => by
      have ih := cauchy_schwarz_supp_sq xs
      by_cases hx : x = 0
      · subst hx
        simp only [vnorm2, vdot, vsuppCount, vsum4, ite_true]
        unfold vnorm2 at ih
        grind
      · simp only [vnorm2, vdot, vsuppCount, vsum4, hx, ite_false]
        have hcast : ((1 + vsuppCount xs : Nat) : Rat) = 1 + (vsuppCount xs : Rat) := by
          simp [Rat.natCast_add]
        rw [hcast]
        have haux : ∀ (a : Rat) (ys : List Rat),
            2 * a * vnorm2 ys ≤ (vsuppCount ys : Rat) * (a * a) + vsum4 ys := by
          intro a ys
          induction ys with
          | nil => simp [vnorm2, vdot, vsuppCount, vsum4]; grind
          | cons y yrs ihy =>
              by_cases hy : y = 0
              · subst hy
                simp only [vnorm2, vdot, vsuppCount, vsum4, ite_true]
                unfold vnorm2 at ihy; grind
              · simp only [vnorm2, vdot, vsuppCount, vsum4, hy, ite_false]
                have hc : ((1 + vsuppCount yrs : Nat) : Rat) = 1 + (vsuppCount yrs : Rat) := by
                  simp [Rat.natCast_add]
                rw [hc]
                have hsq : 0 ≤ (a - y * y) * (a - y * y) := rat_sq_nonneg (a - y * y)
                unfold vnorm2 at ihy
                grind
        have h2 := haux (x * x) xs
        unfold vnorm2 at ih h2
        grind

private theorem col4_mix_upper_bound {r : Nat} (Qsq : Fin r → Fin r → Rat) (ρ4 : Rat)
    (E : Fin r → Rat)
    (hQcol : ∀ b : Fin r, matCol4Norm Qsq b = ρ4)
    (hEnn : ∀ b : Fin r, 0 ≤ E b) (hEsum : sumFin E = 1) :
    sumFin (fun a => (sumFin (fun b => Qsq a b * E b)) * (sumFin (fun b => Qsq a b * E b))) ≤ ρ4 := by
  -- Rewrite (∑_b Qsq a b E b)^2 = ∑_{b1} ∑_{b2} (E b1 * E b2) * (Qsq a b1 * Qsq a b2)
  have hexpand :
      sumFin (fun a => (sumFin (fun b => Qsq a b * E b)) * (sumFin (fun b => Qsq a b * E b))) =
      sumFin (fun b1 => sumFin (fun b2 =>
        (E b1 * E b2) * sumFin (fun a => Qsq a b1 * Qsq a b2))) := by
    have h1 : ∀ a : Fin r,
        (sumFin (fun b => Qsq a b * E b)) * (sumFin (fun b => Qsq a b * E b)) =
        sumFin (fun b1 => sumFin (fun b2 => (E b1 * E b2) * (Qsq a b1 * Qsq a b2))) := by
      intro a
      rw [← sumFin_mul_right]
      apply sumFin_congr; intro b1
      rw [← sumFin_mul_left]
      apply sumFin_congr; intro b2; grind
    rw [sumFin_congr h1, sumFin_swap]
    apply sumFin_congr; intro b1
    rw [sumFin_swap]
    apply sumFin_congr; intro b2
    rw [sumFin_mul_left]
  rw [hexpand]
  -- By AM-GM: 2 * Qsq a b1 * Qsq a b2 <= Qsq a b1 ^ 2 + Qsq a b2 ^ 2,
  -- so ∑_a Qsq a b1 * Qsq a b2 <= (ρ4 + ρ4) / 2 = ρ4!
  have hpair : ∀ b1 b2 : Fin r, sumFin (fun a => Qsq a b1 * Qsq a b2) ≤ ρ4 := by
    intro b1 b2
    have h2le : sumFin (fun a => 2 * (Qsq a b1 * Qsq a b2)) ≤
        sumFin (fun a => Qsq a b1 * Qsq a b1 + Qsq a b2 * Qsq a b2) := by
      apply sumFin_le; intro a
      have hsq := rat_sq_nonneg (Qsq a b1 - Qsq a b2)
      grind
    rw [sumFin_mul_left, sumFin_add] at h2le
    have h1 : sumFin (fun a => Qsq a b1 * Qsq a b1) = ρ4 := hQcol b1
    have h2 : sumFin (fun a => Qsq a b2 * Qsq a b2) = ρ4 := hQcol b2
    rw [h1, h2] at h2le
    grind
  have hstep :
      sumFin (fun b1 => sumFin (fun b2 =>
        (E b1 * E b2) * sumFin (fun a => Qsq a b1 * Qsq a b2))) ≤
      sumFin (fun b1 => sumFin (fun b2 => (E b1 * E b2) * ρ4)) := by
    apply sumFin_le; intro b1
    apply sumFin_le; intro b2
    have henn : 0 ≤ E b1 * E b2 := Rat.mul_nonneg (hEnn b1) (hEnn b2)
    have hle := hpair b1 b2
    have hdiff := Rat.mul_nonneg henn (by grind : 0 ≤ ρ4 - sumFin (fun a => Qsq a b1 * Qsq a b2))
    grind
  have hrhs : sumFin (fun b1 => sumFin (fun b2 => (E b1 * E b2) * ρ4)) = ρ4 := by
    have h1 : ∀ b1 : Fin r, sumFin (fun b2 => (E b1 * E b2) * ρ4) = (E b1 * ρ4) * sumFin E := by
      intro b1
      rw [← sumFin_mul_left]
      apply sumFin_congr; intro b2; grind
    rw [sumFin_congr h1, hEsum]
    have h2 : sumFin (fun b1 => (E b1 * ρ4) * 1) = sumFin E * ρ4 := by
      rw [← sumFin_mul_right]
      apply sumFin_congr; intro b1; grind
    rw [h2, hEsum]; grind
  grind

private theorem factorizedKurtosis_col_uniform_le
    {r : Nat} (hr : 0 < r) (Qsq : Fin r → Fin r → Rat) (ρ4 : Rat)
    (E F : Fin r → Rat) (k : Nat) (hk : 1 ≤ k)
    (hQcol : ∀ b : Fin r, matCol4Norm Qsq b = ρ4)
    (hEnn : ∀ b : Fin r, 0 ≤ E b) (hEsum : sumFin E = 1)
    (hFcs : (1 : Rat) / (k : Rat) ≤ sumFin F) :
    factorizedKurtosis Qsq E F ≤ (r : Rat) * ρ4 * (3 - 2 / (k : Rat)) := by
  have hρ4_nn : 0 ≤ ρ4 := by
    have h0 := hQcol ⟨0, hr⟩
    rw [← h0]
    unfold matCol4Norm
    exact sumFin_nonneg (fun a => rat_sq_nonneg (Qsq a ⟨0, hr⟩))
  have hr_nn : (0 : Rat) ≤ (r : Rat) := rat_natCast_le (Nat.zero_le r)
  have hmix := col4_mix_upper_bound Qsq ρ4 E hQcol hEnn hEsum
  unfold factorizedKurtosis
  have hFsum : sumFin (fun b => matCol4Norm Qsq b * F b) = ρ4 * sumFin F := by
    have h1 : ∀ b : Fin r, matCol4Norm Qsq b * F b = ρ4 * F b := by
      intro b; rw [hQcol b]
    rw [sumFin_congr h1, sumFin_mul_left]
  rw [hFsum]
  have hterm1 : 3 * (r : Rat) * sumFin (fun a =>
      sumFin (fun b => Qsq a b * E b) * sumFin (fun b => Qsq a b * E b)) ≤
      3 * (r : Rat) * ρ4 := by
    have := Rat.mul_nonneg (by grind : 0 ≤ 3 * (r : Rat)) (by grind : 0 ≤ ρ4 -
      sumFin (fun a => sumFin (fun b => Qsq a b * E b) * sumFin (fun b => Qsq a b * E b)))
    grind
  have hterm2 : 2 * (r : Rat) * (ρ4 * ((1 : Rat) / (k : Rat))) ≤ 2 * (r : Rat) * (ρ4 * sumFin F) := by
    have h1 := Rat.mul_nonneg hρ4_nn (by grind : 0 ≤ sumFin F - (1 : Rat) / (k : Rat))
    have h2 := Rat.mul_nonneg (by grind : 0 ≤ 2 * (r : Rat)) h1
    grind
  have heq : (r : Rat) * ρ4 * (3 - 2 / (k : Rat)) =
      3 * (r : Rat) * ρ4 - 2 * (r : Rat) * (ρ4 * ((1 : Rat) / (k : Rat))) := by
    have hk_ne : (k : Rat) ≠ 0 := by
      have : (1 : Rat) ≤ (k : Rat) := rat_natCast_le hk
      grind
    have h2k : (2 : Rat) / (k : Rat) = 2 * ((1 : Rat) / (k : Rat)) := by
      apply (rat_div_eq_iff hk_ne).mpr
      have hc := Rat.div_mul_cancel (a := (1 : Rat)) hk_ne
      grind
    rw [h2k]; grind
  grind

private theorem q3Mat_col4 (b : Fin 3) : matCol4Norm (matSq q3Mat) b = (11 : Rat) / 27 := by
  match b with
  | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ =>
      simp only [matCol4Norm, matSq, q3Mat, sumFin, sumRange]
      grind

private theorem q5CircMat_col4 (b : Fin 5) : matCol4Norm (matSq q5CircMat) b = (3985 : Rat) / 14641 := by
  match b with
  | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ | ⟨4, _⟩ =>
      simp only [matCol4Norm, matSq, q5CircMat, sumFin, sumRange]
      grind

private theorem q5HHMat_col4 (b : Fin 5) : matCol4Norm (matSq q5HHMat) b = (29 : Rat) / 125 := by
  match b with
  | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ | ⟨4, _⟩ =>
      simp only [matCol4Norm, matSq, q5HHMat, sumFin, sumRange]
      grind

private theorem idMat3_col4 (b : Fin 3) : matCol4Norm (matSq (@idMat 3)) b = 1 := by
  match b with
  | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ =>
      simp only [matCol4Norm, matSq, idMat, sumFin, sumRange]
      grind

private theorem idMat5_col4 (b : Fin 5) : matCol4Norm (matSq (@idMat 5)) b = 1 := by
  match b with
  | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ | ⟨3, _⟩ | ⟨4, _⟩ =>
      simp only [matCol4Norm, matSq, idMat, sumFin, sumRange]
      grind

private theorem q5HHMat_orth (i j : Fin 5) :
    sumFin (fun m => q5HHMat i m * q5HHMat j m) = if i = j then 1 else 0 := by
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ | ⟨0, _⟩, ⟨1, _⟩ | ⟨0, _⟩, ⟨2, _⟩ | ⟨0, _⟩, ⟨3, _⟩ | ⟨0, _⟩, ⟨4, _⟩
  | ⟨1, _⟩, ⟨0, _⟩ | ⟨1, _⟩, ⟨1, _⟩ | ⟨1, _⟩, ⟨2, _⟩ | ⟨1, _⟩, ⟨3, _⟩ | ⟨1, _⟩, ⟨4, _⟩
  | ⟨2, _⟩, ⟨0, _⟩ | ⟨2, _⟩, ⟨1, _⟩ | ⟨2, _⟩, ⟨2, _⟩ | ⟨2, _⟩, ⟨3, _⟩ | ⟨2, _⟩, ⟨4, _⟩
  | ⟨3, _⟩, ⟨0, _⟩ | ⟨3, _⟩, ⟨1, _⟩ | ⟨3, _⟩, ⟨2, _⟩ | ⟨3, _⟩, ⟨3, _⟩ | ⟨3, _⟩, ⟨4, _⟩
  | ⟨4, _⟩, ⟨0, _⟩ | ⟨4, _⟩, ⟨1, _⟩ | ⟨4, _⟩, ⟨2, _⟩ | ⟨4, _⟩, ⟨3, _⟩ | ⟨4, _⟩, ⟨4, _⟩ =>
      simp only [q5HHMat, sumFin, sumRange]
      grind

theorem thm6c_ksparse_kurtosis_bounds_q3_q5_paley_vs_haar_and_unmixed
    {r n : Nat} (hr : 0 < r) (Qsq : Fin r → Fin r → Rat) (ρ4 : Rat)
    (x : Fin r → Fin n → Rat) (k d : Nat) (hk : 1 ≤ k)
    (hx_supp : vsuppCount (listOfFin (fun b => listOfFin (fun v => x b v))).flatten ≤ k)
    (hx_norm : sumFin (fun b => sumFin (fun v => x b v * x b v)) = 1)
    (hQcol : ∀ b : Fin r, matCol4Norm Qsq b = ρ4)
    (E3 F3 : Fin 3 → Rat) (hE3nn : ∀ b, 0 ≤ E3 b) (hE3sum : sumFin E3 = 1)
    (hF3cs : (1 : Rat) / (k : Rat) ≤ sumFin F3)
    (E5 F5 : Fin 5 → Rat) (hE5nn : ∀ b, 0 ≤ E5 b) (hE5sum : sumFin E5 = 1)
    (hF5cs : (1 : Rat) / (k : Rat) ≤ sumFin F5)
    (E12 F12 : Fin 12 → Rat) (hE12sum : sumFin E12 = 1)
    (hF12cs : (1 : Rat) / (k : Rat) ≤ sumFin F12) :
    let Ex : Fin r → Rat := fun b => sumFin (fun v => x b v * x b v)
    let Fx : Fin r → Rat := fun b => sumFin (fun v => x b v * x b v * x b v * x b v)
    ((∀ b : Fin r, 0 ≤ Ex b) ∧ sumFin Ex = 1 ∧ (1 : Rat) / (k : Rat) ≤ sumFin Fx) ∧
    factorizedKurtosis Qsq Ex Fx ≤ (r : Rat) * ρ4 * (3 - 2 / (k : Rat)) ∧
    (∀ i j : Fin 5, sumFin (fun m => q5HHMat i m * q5HHMat j m) = if i = j then 1 else 0) ∧
    ((∀ b : Fin 3, matCol4Norm (matSq q3Mat) b = (11 : Rat) / 27) ∧
      (∀ b : Fin 5, matCol4Norm (matSq q5CircMat) b = (3985 : Rat) / 14641) ∧
      (∀ b : Fin 5, matCol4Norm (matSq q5HHMat) b = (29 : Rat) / 125) ∧
      (∀ b : Fin 3, matCol4Norm (matSq (@idMat 3)) b = 1) ∧
      (∀ b : Fin 5, matCol4Norm (matSq (@idMat 5)) b = 1)) ∧
    ((1 : Rat) < (29 : Rat) / 25 ∧ (29 : Rat) / 25 < (11 : Rat) / 9 ∧
      (11 : Rat) / 9 < (19925 : Rat) / 14641 ∧ (19925 : Rat) / 14641 < 3 ∧ (3 : Rat) < 5) ∧
    (factorizedKurtosis (matSq (@idMat 3)) (fun b => if b.val = 0 then 1 else 0)
        (fun b => if b.val = 0 then 1 else 0) = 3 ∧
      factorizedKurtosis (matSq (@idMat 5)) (fun b => if b.val = 0 then 1 else 0)
        (fun b => if b.val = 0 then 1 else 0) = 5) ∧
    (factorizedKurtosis paleyH12Sq E12 F12 = 3 - 2 * sumFin F12 ∧
      factorizedKurtosis paleyH12Sq E12 F12 ≤ 3 - 2 / (k : Rat) ∧
      (3 * k ≤ d + 2 → factorizedKurtosis paleyH12Sq E12 F12 ≤ haarKurtosis d)) ∧
    (factorizedKurtosis (matSq q3Mat) E3 F3 ≤ ((11 : Rat) / 9) * (3 - 2 / (k : Rat)) ∧
      (k ≤ 3 → 39 ≤ d → factorizedKurtosis (matSq q3Mat) E3 F3 < haarKurtosis d)) ∧
    (factorizedKurtosis (matSq q5CircMat) E5 F5 ≤ ((19925 : Rat) / 14641) * (3 - 2 / (k : Rat)) ∧
      factorizedKurtosis (matSq q5HHMat) E5 F5 ≤ ((29 : Rat) / 25) * (3 - 2 / (k : Rat))) := by
  dsimp only
  have hk_pos : (0 : Rat) < (k : Rat) := by
    have : (1 : Rat) ≤ (k : Rat) := rat_natCast_le hk
    grind
  let xList : List Rat := (listOfFin (fun b => listOfFin (fun v => x b v))).flatten
  have hEx_nn : ∀ b : Fin r, 0 ≤ sumFin (fun v => x b v * x b v) := by
    intro b; exact sumFin_nonneg (fun v => rat_sq_nonneg (x b v))
  have hxList_norm : vnorm2 xList = 1 := by
    unfold xList
    rw [vnorm2_flatten_listOfFin]
    rw [sumFin_congr (fun b => vnorm2_listOfFin (fun v => x b v)), hx_norm]
  have hxList_sum4 : vsum4 xList = sumFin (fun b => sumFin (fun v => x b v * x b v * x b v * x b v)) := by
    unfold xList
    rw [vsum4_flatten_listOfFin]
    exact sumFin_congr (fun b => vsum4_listOfFin (fun v => x b v))
  have hFx_cs : (1 : Rat) / (k : Rat) ≤ sumFin (fun b => sumFin (fun v => x b v * x b v * x b v * x b v)) := by
    rw [← hxList_sum4]
    have hcs := cauchy_schwarz_supp_sq xList
    rw [hxList_norm] at hcs
    have hvsum4_nn : 0 ≤ vsum4 xList := by
      have haux : ∀ l : List Rat, 0 ≤ vsum4 l := by
        intro l
        induction l with
        | nil => simp [vsum4]
        | cons a rest iha =>
            simp only [vsum4]
            have h4 : 0 ≤ a * a * a * a := by
              have h2 := rat_sq_nonneg a
              have : a * a * a * a = (a * a) * (a * a) := by grind
              rw [this]; exact Rat.mul_nonneg h2 h2
            grind
      exact haux xList
    have hsk : (vsuppCount xList : Rat) ≤ (k : Rat) := rat_natCast_le hx_supp
    have h1le : (1 : Rat) ≤ (k : Rat) * vsum4 xList := by
      have := Rat.mul_nonneg (by grind : 0 ≤ (k : Rat) - (vsuppCount xList : Rat)) hvsum4_nn
      grind
    rw [rat_div_le_iff hk_pos]; grind
  have hgen := factorizedKurtosis_col_uniform_le hr Qsq ρ4
    (fun b => sumFin (fun v => x b v * x b v))
    (fun b => sumFin (fun v => x b v * x b v * x b v * x b v))
    k hk hQcol hEx_nn hx_norm hFx_cs
  have hid3_att :
      factorizedKurtosis (matSq (@idMat 3)) (fun b => if b.val = 0 then 1 else 0)
        (fun b => if b.val = 0 then 1 else 0) = 3 := by
    simp only [factorizedKurtosis, matCol4Norm, matSq, idMat, sumFin, sumRange]; grind
  have hid5_att :
      factorizedKurtosis (matSq (@idMat 5)) (fun b => if b.val = 0 then 1 else 0)
        (fun b => if b.val = 0 then 1 else 0) = 5 := by
    simp only [factorizedKurtosis, matCol4Norm, matSq, idMat, sumFin, sumRange]; grind
  have hpaley_eq : factorizedKurtosis paleyH12Sq E12 F12 = 3 - 2 * sumFin F12 := by
    unfold factorizedKurtosis paleyH12Sq
    have hp : ∀ a : Fin 12, sumFin (fun b => ((1 : Rat) / 12) * E12 b) = (1 : Rat) / 12 := by
      intro a; rw [sumFin_mul_left, hE12sum]; grind
    have hterm1 : sumFin (fun a : Fin 12 =>
        sumFin (fun b => ((1 : Rat) / 12) * E12 b) * sumFin (fun b => ((1 : Rat) / 12) * E12 b)) =
        (1 : Rat) / 12 := by
      have hconst : ∀ a : Fin 12,
          sumFin (fun b => ((1 : Rat) / 12) * E12 b) * sumFin (fun b => ((1 : Rat) / 12) * E12 b) =
          (1 : Rat) / 144 := by
        intro a; rw [hp a]; grind
      rw [sumFin_congr hconst, sumFin_const]
      have h12 : ((12 : Nat) : Rat) = 12 := rfl
      rw [h12]; grind
    have hterm2 : sumFin (fun b : Fin 12 => matCol4Norm (fun _ _ : Fin 12 => (1 : Rat) / 12) b * F12 b) =
        ((1 : Rat) / 12) * sumFin F12 := by
      have hcol : ∀ b : Fin 12, matCol4Norm (fun _ _ : Fin 12 => (1 : Rat) / 12) b = (1 : Rat) / 12 := by
        intro b; unfold matCol4Norm; rw [sumFin_const]
        have h12 : ((12 : Nat) : Rat) = 12 := rfl
        rw [h12]; grind
      rw [sumFin_congr (fun b => by rw [hcol b]), sumFin_mul_left]
    rw [hterm1, hterm2]
    have h12 : ((12 : Nat) : Rat) = 12 := rfl
    rw [h12]; grind
  have hpaley_le : factorizedKurtosis paleyH12Sq E12 F12 ≤ 3 - 2 / (k : Rat) := by
    rw [hpaley_eq]
    have h2k : (2 : Rat) / (k : Rat) = 2 * ((1 : Rat) / (k : Rat)) := by
      apply (rat_div_eq_iff (by grind : (k : Rat) ≠ 0)).mpr
      have hc := Rat.div_mul_cancel (a := (1 : Rat)) (by grind : (k : Rat) ≠ 0)
      grind
    rw [h2k]; grind
  have hpaley_haar : 3 * k ≤ d + 2 → factorizedKurtosis paleyH12Sq E12 F12 ≤ haarKurtosis d := by
    intro hkd
    have hkd_r : 3 * (k : Rat) ≤ (d : Rat) + 2 := by
      have h1 : ((3 * k : Nat) : Rat) ≤ ((d + 2 : Nat) : Rat) := rat_natCast_le hkd
      simpa [Rat.natCast_add, Rat.natCast_mul] using h1
    unfold haarKurtosis
    have hd2_pos : (0 : Rat) < (d : Rat) + 2 := by
      have : (0 : Rat) ≤ (d : Rat) := rat_natCast_le (Nat.zero_le d)
      grind
    have hsub : 3 - 2 / (k : Rat) ≤ (3 * (d : Rat)) / ((d : Rat) + 2) := by
      rw [rat_le_div_iff hd2_pos]
      have hmul : (3 - 2 / (k : Rat)) * ((d : Rat) + 2) ≤ 3 * (d : Rat) ↔
          6 ≤ (2 / (k : Rat)) * ((d : Rat) + 2) := by grind
      rw [hmul]
      have h6 : (6 : Rat) * (k : Rat) ≤ 2 * ((d : Rat) + 2) := by grind
      have hdiv : (6 : Rat) ≤ (2 * ((d : Rat) + 2)) / (k : Rat) := (rat_le_div_iff hk_pos).mpr h6
      have heq : (2 * ((d : Rat) + 2)) / (k : Rat) = (2 / (k : Rat)) * ((d : Rat) + 2) := by
        apply (rat_div_eq_iff (by grind : (k : Rat) ≠ 0)).mpr
        have hc := Rat.div_mul_cancel (a := (2 : Rat)) (by grind : (k : Rat) ≠ 0)
        grind
      rw [heq] at hdiv; exact hdiv
    grind
  have hq3_le : factorizedKurtosis (matSq q3Mat) E3 F3 ≤ ((11 : Rat) / 9) * (3 - 2 / (k : Rat)) := by
    have h := factorizedKurtosis_col_uniform_le (by omega) (matSq q3Mat) ((11 : Rat) / 27) E3 F3 k hk
      q3Mat_col4 hE3nn hE3sum hF3cs
    have hcoef : ((3 : Nat) : Rat) * ((11 : Rat) / 27) = (11 : Rat) / 9 := by grind
    rw [hcoef] at h; exact h
  have hq3_haar : k ≤ 3 → 39 ≤ d → factorizedKurtosis (matSq q3Mat) E3 F3 < haarKurtosis d := by
    intro hk3 hd39
    have hk_le3 : (k : Rat) ≤ 3 := rat_natCast_le hk3
    have hd_ge39 : (39 : Rat) ≤ (d : Rat) := rat_natCast_le hd39
    have h2k_ge : (2 : Rat) / 3 ≤ (2 : Rat) / (k : Rat) := by
      rw [rat_le_div_iff hk_pos]; grind
    have hlhs_le : ((11 : Rat) / 9) * (3 - 2 / (k : Rat)) ≤ (77 : Rat) / 27 := by grind
    unfold haarKurtosis
    have hd2_pos : (0 : Rat) < (d : Rat) + 2 := by grind
    have h77_lt : (77 : Rat) / 27 < (3 * (d : Rat)) / ((d : Rat) + 2) := by
      rw [rat_lt_div_iff hd2_pos]; grind
    grind
  have hq5c_le : factorizedKurtosis (matSq q5CircMat) E5 F5 ≤
      ((19925 : Rat) / 14641) * (3 - 2 / (k : Rat)) := by
    have h := factorizedKurtosis_col_uniform_le (by omega) (matSq q5CircMat) ((3985 : Rat) / 14641)
      E5 F5 k hk q5CircMat_col4 hE5nn hE5sum hF5cs
    have hcoef : ((5 : Nat) : Rat) * ((3985 : Rat) / 14641) = (19925 : Rat) / 14641 := by grind
    rw [hcoef] at h; exact h
  have hq5h_le : factorizedKurtosis (matSq q5HHMat) E5 F5 ≤
      ((29 : Rat) / 25) * (3 - 2 / (k : Rat)) := by
    have h := factorizedKurtosis_col_uniform_le (by omega) (matSq q5HHMat) ((29 : Rat) / 125)
      E5 F5 k hk q5HHMat_col4 hE5nn hE5sum hF5cs
    have hcoef : ((5 : Nat) : Rat) * ((29 : Rat) / 125) = (29 : Rat) / 25 := by grind
    rw [hcoef] at h; exact h
  refine ⟨⟨hEx_nn, hx_norm, hFx_cs⟩, hgen, q5HHMat_orth,
          ⟨q3Mat_col4, q5CircMat_col4, q5HHMat_col4, idMat3_col4, idMat5_col4⟩, by grind,
          ⟨hid3_att, hid5_att⟩,
          ⟨hpaley_eq, hpaley_le, hpaley_haar⟩, ⟨hq3_le, hq3_haar⟩, ⟨hq5c_le, hq5h_le⟩⟩

private theorem cauchy_schwarz_bounded_coeff (B : Rat) (hB : 0 ≤ B) :
    ∀ (a x : List Rat), a.length = x.length → (∀ c ∈ a, c * c ≤ B) →
      vdot a x * vdot a x ≤ B * (vsuppCount x : Rat) * vnorm2 x
  | [], [], _, _ => by simp [vdot, vsuppCount, vnorm2]
  | _ :: _, [], h, _ => by simp at h
  | [], _ :: _, h, _ => by simp at h
  | c :: cs, y :: ys, hlen, hbd => by
      simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
      have hc : c * c ≤ B := hbd c (List.Mem.head cs)
      have hcs : ∀ z ∈ cs, z * z ≤ B := fun z hz => hbd z (List.Mem.tail c hz)
      have ih := cauchy_schwarz_bounded_coeff B hB cs ys hlen hcs
      by_cases hy : y = 0
      · subst hy
        simp only [vdot, vsuppCount, vnorm2, ite_true]
        unfold vnorm2 at ih; grind
      · simp only [vdot, vsuppCount, vnorm2, hy, ite_false]
        have hcast : ((1 + vsuppCount ys : Nat) : Rat) = 1 + (vsuppCount ys : Rat) := by
          simp [Rat.natCast_add]
        rw [hcast]
        have hcross : ∀ (t : Rat) (as xs : List Rat),
            as.length = xs.length → (∀ z ∈ as, z * z ≤ B) →
            2 * t * vdot as xs ≤ (vsuppCount xs : Rat) * (t * t) + B * vnorm2 xs := by
          intro t as xs hl hb
          induction as generalizing xs with
          | nil =>
              cases xs with
              | nil => simp [vdot, vsuppCount, vnorm2]; grind
              | cons _ _ => simp at hl
          | cons u us ihu =>
              cases xs with
              | nil => simp at hl
              | cons v vs =>
                  simp only [List.length_cons, Nat.add_right_cancel_iff] at hl
                  have hu : u * u ≤ B := hb u (List.Mem.head us)
                  have hus : ∀ z ∈ us, z * z ≤ B := fun z hz => hb z (List.Mem.tail u hz)
                  have ihv := ihu vs hl hus
                  by_cases hv : v = 0
                  · subst hv
                    simp only [vdot, vsuppCount, vnorm2, ite_true]
                    unfold vnorm2 at ihv; grind
                  · simp only [vdot, vsuppCount, vnorm2, hv, ite_false]
                    have hc1 : ((1 + vsuppCount vs : Nat) : Rat) = 1 + (vsuppCount vs : Rat) := by
                      simp [Rat.natCast_add]
                    rw [hc1]
                    have hsq : 0 ≤ (t - u * v) * (t - u * v) := rat_sq_nonneg (t - u * v)
                    have huv : (u * v) * (u * v) ≤ B * (v * v) := by
                      have := Rat.mul_nonneg (by grind : 0 ≤ B - u * u) (rat_sq_nonneg v)
                      grind
                    unfold vnorm2 at ihv
                    grind
        have hcr := hcross (c * y) cs ys hlen hcs
        have hcy2 : (c * y) * (c * y) ≤ B * (y * y) := by
          have := Rat.mul_nonneg (by grind : 0 ≤ B - c * c) (rat_sq_nonneg y)
          grind
        have hms_nn : (0 : Rat) ≤ (vsuppCount ys : Rat) := rat_natCast_le (Nat.zero_le (vsuppCount ys))
        have hcy2_m : (vsuppCount ys : Rat) * ((c * y) * (c * y)) ≤
            (vsuppCount ys : Rat) * (B * (y * y)) := by
          have := Rat.mul_nonneg hms_nn (by grind : 0 ≤ B * (y * y) - (c * y) * (c * y))
          grind
        unfold vnorm2 at ih hcr
        grind

private theorem vdot_listOfFinAux {n : Nat} (f g : Fin n → Rat) :
    ∀ (k : Nat) (hk : k ≤ n),
      vdot (listOfFinAux f k hk) (listOfFinAux g k hk) =
        sumRange (fun i => if h : i < n then f ⟨i, h⟩ * g ⟨i, h⟩ else 0) k
  | 0, _ => by simp [listOfFinAux, vdot, sumRange]
  | k + 1, hk => by
      have hlen : (listOfFinAux f k (Nat.le_of_succ_le hk)).length =
          (listOfFinAux g k (Nat.le_of_succ_le hk)).length := by
        have hL : ∀ {α : Type} (p : Fin n → α) (m : Nat) (hm : m ≤ n),
            (listOfFinAux p m hm).length = m := by
          intro α p m hm
          induction m with
          | zero => rfl
          | succ j ihj => simp [listOfFinAux, ihj (Nat.le_of_succ_le hm)]
        rw [hL f k _, hL g k _]
      have happ : ∀ (a1 a2 b1 b2 : List Rat), a1.length = b1.length →
          vdot (a1 ++ a2) (b1 ++ b2) = vdot a1 b1 + vdot a2 b2 := by
        intro a1 a2 b1 b2 hl
        induction a1 generalizing b1 with
        | nil =>
            cases b1 with
            | nil => simp [vdot]; grind
            | cons _ _ => simp at hl
        | cons u us ihu =>
            cases b1 with
            | nil => simp at hl
            | cons v vs =>
                simp only [List.length_cons, Nat.add_right_cancel_iff] at hl
                simp only [List.cons_append, vdot, ihu vs hl]; grind
      have hk' : k < n := Nat.lt_of_succ_le hk
      simp only [listOfFinAux, sumRange, hk', dite_true]
      rw [happ _ _ _ _ hlen, vdot_listOfFinAux f g k (Nat.le_of_succ_le hk)]
      simp [vdot]; grind

private theorem vdot_listOfFin {n : Nat} (f g : Fin n → Rat) :
    vdot (listOfFin f) (listOfFin g) = sumFin (fun i => f i * g i) := by
  unfold listOfFin sumFin
  exact vdot_listOfFinAux f g n (Nat.le_refl n)

private theorem listOfFinAux_length {α : Type} {n : Nat} (f : Fin n → α) :
    ∀ (k : Nat) (hk : k ≤ n), (listOfFinAux f k hk).length = k
  | 0, _ => rfl
  | k + 1, hk => by simp [listOfFinAux, listOfFinAux_length f k (Nat.le_of_succ_le hk)]

private theorem listOfFin_length {α : Type} {n : Nat} (f : Fin n → α) :
    (listOfFin f).length = n :=
  listOfFinAux_length f n (Nat.le_refl n)

private theorem flatten_listOfFinAux_length {α : Type} {n m : Nat}
    (f : Fin n → List α) (hf : ∀ i, (f i).length = m) :
    ∀ (k : Nat) (hk : k ≤ n), (listOfFinAux f k hk).flatten.length = k * m
  | 0, _ => by simp [listOfFinAux]
  | k + 1, hk => by
      simp only [listOfFinAux, List.flatten_append, List.length_append, List.flatten_cons,
                 List.flatten_nil, List.append_nil, flatten_listOfFinAux_length f hf k (Nat.le_of_succ_le hk),
                 hf ⟨k, hk⟩]
      rw [Nat.add_mul, Nat.one_mul]

private theorem flatten_listOfFin_length {α : Type} {n m : Nat}
    (f : Fin n → List α) (hf : ∀ i, (f i).length = m) :
    (listOfFin f).flatten.length = n * m :=
  flatten_listOfFinAux_length f hf n (Nat.le_refl n)

private theorem vdot_flatten_listOfFinAux {n m : Nat}
    (f g : Fin n → List Rat)
    (hf : ∀ i, (f i).length = m) (hg : ∀ i, (g i).length = m) :
    ∀ (k : Nat) (hk : k ≤ n),
      vdot (listOfFinAux f k hk).flatten (listOfFinAux g k hk).flatten =
        sumRange (fun i => if h : i < n then vdot (f ⟨i, h⟩) (g ⟨i, h⟩) else 0) k
  | 0, _ => by simp [listOfFinAux, vdot, sumRange]
  | k + 1, hk => by
      have happ : ∀ (a1 a2 b1 b2 : List Rat), a1.length = b1.length →
          vdot (a1 ++ a2) (b1 ++ b2) = vdot a1 b1 + vdot a2 b2 := by
        intro a1 a2 b1 b2 hl
        induction a1 generalizing b1 with
        | nil =>
            cases b1 with
            | nil => simp [vdot]; grind
            | cons _ _ => simp at hl
        | cons u us ihu =>
            cases b1 with
            | nil => simp at hl
            | cons v vs =>
                simp only [List.length_cons, Nat.add_right_cancel_iff] at hl
                simp only [List.cons_append, vdot, ihu vs hl]; grind
      have hlen : (listOfFinAux f k (Nat.le_of_succ_le hk)).flatten.length =
          (listOfFinAux g k (Nat.le_of_succ_le hk)).flatten.length := by
        rw [flatten_listOfFinAux_length f hf k _, flatten_listOfFinAux_length g hg k _]
      have hk' : k < n := Nat.lt_of_succ_le hk
      simp only [listOfFinAux, List.flatten_append, sumRange, hk', dite_true]
      rw [happ _ _ _ _ hlen, vdot_flatten_listOfFinAux f g hf hg k (Nat.le_of_succ_le hk)]
      simp [List.flatten]

private theorem vdot_flatten_listOfFin {n m : Nat}
    (f g : Fin n → List Rat)
    (hf : ∀ i, (f i).length = m) (hg : ∀ i, (g i).length = m) :
    vdot (listOfFin f).flatten (listOfFin g).flatten = sumFin (fun i => vdot (f i) (g i)) := by
  unfold listOfFin sumFin
  exact vdot_flatten_listOfFinAux f g hf hg n (Nat.le_refl n)

private theorem mem_listOfFinAux {α : Type} {n : Nat} (f : Fin n → α) :
    ∀ (k : Nat) (hk : k ≤ n) (z : α),
      z ∈ listOfFinAux f k hk → ∃ i : Fin n, f i = z
  | 0, _, _, h => by simp [listOfFinAux] at h
  | k + 1, hk, z, h => by
      simp only [listOfFinAux, List.mem_append, List.mem_singleton] at h
      rcases h with hprev | heq
      · exact mem_listOfFinAux f k (Nat.le_of_succ_le hk) z hprev
      · exact ⟨⟨k, hk⟩, heq.symm⟩

private theorem mem_flatten_listOfFin {α : Type} {n : Nat} (f : Fin n → List α) (z : α)
    (hz : z ∈ (listOfFin f).flatten) : ∃ i : Fin n, z ∈ f i := by
  rw [List.mem_flatten] at hz
  obtain ⟨l, hl_mem, hz_l⟩ := hz
  obtain ⟨i, hi⟩ := mem_listOfFinAux f n (Nat.le_refl n) l hl_mem
  rw [← hi] at hz_l
  exact ⟨i, hz_l⟩

private theorem vsuppCount_listOfFinAux_zero {n : Nat} (f : Fin n → Rat)
    (hf : ∀ i : Fin n, f i = 0) :
    ∀ (k : Nat) (hk : k ≤ n), vsuppCount (listOfFinAux f k hk) = 0
  | 0, _ => by simp [listOfFinAux, vsuppCount]
  | k + 1, hk => by
      simp only [listOfFinAux, vsuppCount_append, vsuppCount_listOfFinAux_zero f hf k (Nat.le_of_succ_le hk),
                 vsuppCount, hf ⟨k, hk⟩, ite_true]

private theorem vsuppCount_listOfFinAux_delta {n : Nat} (f : Fin n → Rat)
    (hf0 : ∀ h : 0 < n, f ⟨0, h⟩ ≠ 0) (hfpos : ∀ i : Fin n, i.val ≠ 0 → f i = 0) :
    ∀ (k : Nat) (hk : k ≤ n), 0 < k → vsuppCount (listOfFinAux f k hk) = 1
  | 0, _, hk0 => by omega
  | k + 1, hk, _ => by
      by_cases hk0 : k = 0
      · subst hk0
        have h0 : f ⟨0, hk⟩ ≠ 0 := hf0 hk
        simp [listOfFinAux, vsuppCount, h0]
      · have ih := vsuppCount_listOfFinAux_delta f hf0 hfpos k (Nat.le_of_succ_le hk) (by omega)
        have hfz : f ⟨k, hk⟩ = 0 := hfpos ⟨k, hk⟩ hk0
        simp [listOfFinAux, vsuppCount_append, ih, vsuppCount, hfz]

theorem thm6d_unified_ksparse_linf_flattening_q5_paley_vs_unmixed
    {r n : Nat} (hr : 0 < r) (hn : 0 < n)
    (Q_num : Fin r → Fin r → Rat) (sqQ M_sq : Rat)
    (hsqQ : 0 ≤ sqQ)
    (hM : ∀ a b : Fin r, sqQ * (Q_num a b * Q_num a b) ≤ M_sq)
    (H_int : Fin n → Fin n → Int) (hH : ∀ u v : Fin n, H_int u v * H_int u v = 1)
    (S : Fin r → Fin n → Int) (hS : ∀ b v, S b v * S b v = 1)
    (x : Fin r → Fin n → Rat) (k : Nat)
    (hsupp : vsuppCount (listOfFin (fun b => listOfFin (fun v => x b v))).flatten ≤ k)
    (hnorm : sumFin (fun b => sumFin (fun v => x b v * x b v)) = 1)
    (a : Fin r) (u : Fin n) :
    (sqQ / (n : Rat)) *
        (factorizedUnnormApply Q_num H_int S x a u * factorizedUnnormApply Q_num H_int S x a u) ≤
      ((r : Rat) * M_sq) * ((k : Rat) / ((r * n : Nat) : Rat)) ∧
    (∀ i j : Fin 12, ((1 : Rat) / 12) * ((paleyH12Int i j : Rat) * (paleyH12Int i j : Rat)) ≤ (1 : Rat) / 12) ∧
    (∀ i j : Fin 5, q5CircMat i j * q5CircMat i j ≤ (36 : Rat) / 121) ∧
    (∀ i j : Fin 5, q5HHMat i j * q5HHMat i j ≤ (9 : Rat) / 25) ∧
    ((12 : Rat) * ((1 : Rat) / 12) = 1 ∧
      (5 : Rat) * ((36 : Rat) / 121) = (180 : Rat) / 121 ∧
      (180 : Rat) / 121 < (9 : Rat) / 5 ∧
      (9 : Rat) / 5 < 5 ∧
      ((5 : Rat) / ((180 : Rat) / 121) = (121 : Rat) / 36 ∧ (336 : Rat) / 100 < (121 : Rat) / 36)) ∧
    (∃ (x1 : Fin 5 → Fin n → Rat),
      vsuppCount (listOfFin (fun b => listOfFin (fun v => x1 b v))).flatten = 1 ∧
      sumFin (fun b => sumFin (fun v => x1 b v * x1 b v)) = 1 ∧
      ((1 : Rat) / (n : Rat)) *
        (factorizedUnnormApply q5CircMat H_int (fun _ _ => 1) x1 ⟨0, by decide⟩ ⟨0, hn⟩ *
         factorizedUnnormApply q5CircMat H_int (fun _ _ => 1) x1 ⟨0, by decide⟩ ⟨0, hn⟩) =
        ((180 : Rat) / 121) * ((1 : Rat) / ((5 * n : Nat) : Rat)) ∧
      ((1 : Rat) / (n : Rat)) *
        (factorizedUnnormApply (@idMat 5) H_int (fun _ _ => 1) x1 ⟨0, by decide⟩ ⟨0, hn⟩ *
         factorizedUnnormApply (@idMat 5) H_int (fun _ _ => 1) x1 ⟨0, by decide⟩ ⟨0, hn⟩) =
        (5 : Rat) * ((1 : Rat) / ((5 * n : Nat) : Rat))) := by
  have hr_pos : (0 : Rat) < (r : Rat) := rat_natCast_lt hr
  have hn_pos : (0 : Rat) < (n : Rat) := rat_natCast_lt hn
  have hr_ne : (r : Rat) ≠ 0 := by grind
  have hn_ne : (n : Rat) ≠ 0 := by grind
  have hH_rat : ∀ u v : Fin n, (H_int u v : Rat) * (H_int u v : Rat) = 1 := by
    intro u' v'
    have h1 := hH u' v'
    have h2 : ((H_int u' v' * H_int u' v' : Int) : Rat) = 1 := by rw [h1]; rfl
    simpa [Rat.intCast_mul] using h2
  have hS_rat : ∀ b v, (S b v : Rat) * (S b v : Rat) = 1 := by
    intro b v
    have h1 := hS b v
    have h2 : ((S b v * S b v : Int) : Rat) = 1 := by rw [h1]; rfl
    simpa [Rat.intCast_mul] using h2
  have hbound :
      (sqQ / (n : Rat)) *
        (factorizedUnnormApply Q_num H_int S x a u * factorizedUnnormApply Q_num H_int S x a u) ≤
      ((r : Rat) * M_sq) * ((k : Rat) / ((r * n : Nat) : Rat)) := by
    by_cases hsq0 : sqQ = 0
    · subst hsq0
      have hM_nn : 0 ≤ M_sq := by
        have := hM a ⟨0, hr⟩; grind
      have hdiv_nn : 0 ≤ (k : Rat) / ((r * n : Nat) : Rat) :=
        rat_div_nonneg (rat_natCast_le (Nat.zero_le k))
          (rat_natCast_lt (Nat.mul_pos hr hn))
      have hrhs_nn : 0 ≤ ((r : Rat) * M_sq) * ((k : Rat) / ((r * n : Nat) : Rat)) :=
        Rat.mul_nonneg (Rat.mul_nonneg (by grind) hM_nn) hdiv_nn
      grind
    · have hsq_pos : 0 < sqQ := by grind
      let coeffList : List Rat :=
        (listOfFin (fun b : Fin r =>
          listOfFin (fun v : Fin n => Q_num a b * (H_int u v : Rat) * (S b v : Rat)))).flatten
      let xList : List Rat :=
        (listOfFin (fun b : Fin r => listOfFin (fun v : Fin n => x b v))).flatten
      have hdot_eq : vdot coeffList xList = factorizedUnnormApply Q_num H_int S x a u := by
        unfold coeffList xList factorizedUnnormApply
        rw [vdot_flatten_listOfFin _ _ (fun _ => listOfFin_length _) (fun _ => listOfFin_length _)]
        exact sumFin_congr (fun b => vdot_listOfFin _ _)
      have hlen_eq : coeffList.length = xList.length := by
        unfold coeffList xList
        rw [flatten_listOfFin_length _ (fun _ => listOfFin_length _),
            flatten_listOfFin_length _ (fun _ => listOfFin_length _)]
      have hnorm_x : vnorm2 xList = 1 := by
        unfold xList
        rw [vnorm2_flatten_listOfFin]
        have h1 : ∀ b : Fin r, vnorm2 (listOfFin (fun v : Fin n => x b v)) =
            sumFin (fun v => x b v * x b v) := fun b => vnorm2_listOfFin _
        rw [sumFin_congr h1, hnorm]
      have hM_nn : 0 ≤ M_sq := by
        have h0 := hM a ⟨0, hr⟩
        have := Rat.mul_nonneg hsqQ (rat_sq_nonneg (Q_num a ⟨0, hr⟩))
        grind
      have hcoeff_bd : ∀ c ∈ coeffList, c * c ≤ M_sq / sqQ := by
        intro c hc
        obtain ⟨b, hb⟩ := mem_flatten_listOfFin _ c hc
        obtain ⟨v, hv⟩ := mem_listOfFinAux _ n (Nat.le_refl n) c hb
        rw [← hv]
        have hhv := hH_rat u v
        have hsv := hS_rat b v
        have hsq_eq : (Q_num a b * (H_int u v : Rat) * (S b v : Rat)) *
            (Q_num a b * (H_int u v : Rat) * (S b v : Rat)) = Q_num a b * Q_num a b := by
          have : (Q_num a b * (H_int u v : Rat) * (S b v : Rat)) *
              (Q_num a b * (H_int u v : Rat) * (S b v : Rat)) =
              (Q_num a b * Q_num a b) * ((H_int u v : Rat) * (H_int u v : Rat)) *
              ((S b v : Rat) * (S b v : Rat)) := by grind
          rw [this, hhv, hsv]; grind
        rw [hsq_eq, rat_le_div_iff hsq_pos]
        have := hM a b; grind
      have hB_nn : 0 ≤ M_sq / sqQ := rat_div_nonneg hM_nn hsq_pos
      have hcs := cauchy_schwarz_bounded_coeff (M_sq / sqQ) hB_nn coeffList xList hlen_eq hcoeff_bd
      rw [hdot_eq, hnorm_x] at hcs
      have hsupp_r : (vsuppCount xList : Rat) ≤ (k : Rat) := rat_natCast_le hsupp
      have hmul_sqQ : sqQ * (factorizedUnnormApply Q_num H_int S x a u *
          factorizedUnnormApply Q_num H_int S x a u) ≤ M_sq * (k : Rat) := by
        have h1 : sqQ * (M_sq / sqQ) = M_sq := by
          have hc := Rat.div_mul_cancel (a := M_sq) (by grind : sqQ ≠ 0)
          grind
        have h2 := Rat.mul_nonneg hsqQ (by grind : 0 ≤ (M_sq / sqQ) * (vsuppCount xList : Rat) * 1 -
          factorizedUnnormApply Q_num H_int S x a u * factorizedUnnormApply Q_num H_int S x a u)
        have h3 := Rat.mul_nonneg hM_nn (by grind : 0 ≤ (k : Rat) - (vsuppCount xList : Rat))
        have : sqQ * ((M_sq / sqQ) * (vsuppCount xList : Rat) * 1) = M_sq * (vsuppCount xList : Rat) := by
          rw [← h1]; grind
        grind
      have hrhs_eq : ((r : Rat) * M_sq) * ((k : Rat) / ((r * n : Nat) : Rat)) =
          (M_sq * (k : Rat)) / (n : Rat) := by
        have hcast : ((r * n : Nat) : Rat) = (r : Rat) * (n : Rat) := by simp [Rat.natCast_mul]
        rw [hcast]
        have hrn_ne : (r : Rat) * (n : Rat) ≠ 0 := by
          have := rat_mul_pos hr_pos hn_pos; grind
        symm
        apply (rat_div_eq_iff hn_ne).mpr
        have hc := Rat.div_mul_cancel (a := (k : Rat)) hrn_ne
        have : ((r : Rat) * M_sq) * ((k : Rat) / ((r : Rat) * (n : Rat))) * (n : Rat) =
            M_sq * (((k : Rat) / ((r : Rat) * (n : Rat))) * ((r : Rat) * (n : Rat))) := by grind
        rw [this, hc]
      rw [hrhs_eq]
      have hlhs_eq : (sqQ / (n : Rat)) *
          (factorizedUnnormApply Q_num H_int S x a u * factorizedUnnormApply Q_num H_int S x a u) =
          (sqQ * (factorizedUnnormApply Q_num H_int S x a u * factorizedUnnormApply Q_num H_int S x a u)) /
            (n : Rat) := by
        symm
        apply (rat_div_eq_iff hn_ne).mpr
        have hc := Rat.div_mul_cancel (a := sqQ) hn_ne
        grind
      rw [hlhs_eq, rat_div_le_iff hn_pos]
      have hc := Rat.div_mul_cancel (a := M_sq * (k : Rat)) hn_ne
      rw [hc]; exact hmul_sqQ
  have hpaley_sq_bd : ∀ i j : Fin 12,
      ((1 : Rat) / 12) * ((paleyH12Int i j : Rat) * (paleyH12Int i j : Rat)) ≤ (1 : Rat) / 12 := by
    intro i j
    have h1 : paleyH12Int i j * paleyH12Int i j = 1 := thm6a_paley_h12_exact_orthogonality_and_flatness.1 i j
    have h2 : ((paleyH12Int i j * paleyH12Int i j : Int) : Rat) = 1 := by rw [h1]; rfl
    have h3 : (paleyH12Int i j : Rat) * (paleyH12Int i j : Rat) = 1 := by
      simpa [Rat.intCast_mul] using h2
    rw [h3]; grind
  have hq5c_sq_bd : ∀ i j : Fin 5, q5CircMat i j * q5CircMat i j ≤ (36 : Rat) / 121 := by
    intro i j
    unfold q5CircMat
    split <;> grind
  have hq5h_sq_bd : ∀ i j : Fin 5, q5HHMat i j * q5HHMat i j ≤ (9 : Rat) / 25 := by
    intro i j
    unfold q5HHMat
    split <;> grind
  refine ⟨hbound, hpaley_sq_bd, hq5c_sq_bd, hq5h_sq_bd, by grind, ?_⟩
  -- Sharpness witness for Q5_circ and unmixed I_5 at (b=0, v=0)
  let x1 : Fin 5 → Fin n → Rat := fun b v =>
    if b.val = 0 ∧ v.val = 0 then 1 else 0
  have hsupp_x1 : vsuppCount (listOfFin (fun b => listOfFin (fun v => x1 b v))).flatten = 1 := by
    have hrow0 : vsuppCount (listOfFin (fun v : Fin n => x1 ⟨0, by decide⟩ v)) = 1 := by
      unfold listOfFin
      apply vsuppCount_listOfFinAux_delta _ _ _ n (Nat.le_refl n) hn
      · intro _; simp [x1]
      · intro i hi; simp [x1, hi]
    have hrow_pos : ∀ (b : Fin 5), b.val ≠ 0 →
        vsuppCount (listOfFin (fun v : Fin n => x1 b v)) = 0 := by
      intro b hb
      unfold listOfFin
      apply vsuppCount_listOfFinAux_zero
      intro v
      have hne : ¬ (b.val = 0 ∧ v.val = 0) := fun h => hb h.1
      simp only [x1, hne, ite_false]
    have h1 := hrow_pos ⟨1, by decide⟩ (by decide)
    have h2 := hrow_pos ⟨2, by decide⟩ (by decide)
    have h3 := hrow_pos ⟨3, by decide⟩ (by decide)
    have h4 := hrow_pos ⟨4, by decide⟩ (by decide)
    change vsuppCount (listOfFinAux (fun b : Fin 5 => listOfFin (fun v => x1 b v)) 5 (Nat.le_refl 5)).flatten = 1
    simp only [listOfFinAux, List.flatten_append, List.flatten_cons, List.flatten_nil,
               List.append_nil, List.nil_append, vsuppCount_append, hrow0, h1, h2, h3, h4]
  have happly_gen : ∀ (Q : Fin 5 → Fin 5 → Rat),
      factorizedUnnormApply Q H_int (fun _ _ => 1) x1 ⟨0, by decide⟩ ⟨0, hn⟩ =
        Q ⟨0, by decide⟩ ⟨0, by decide⟩ * (H_int ⟨0, hn⟩ ⟨0, hn⟩ : Rat) := by
    intro Q
    unfold factorizedUnnormApply
    have hinner_app : ∀ b : Fin 5,
        sumFin (fun v : Fin n => Q ⟨0, by decide⟩ b * (H_int ⟨0, hn⟩ v : Rat) *
          ((1 : Int) : Rat) * x1 b v) =
        if b.val = 0 then Q ⟨0, by decide⟩ b * (H_int ⟨0, hn⟩ ⟨0, hn⟩ : Rat) else 0 := by
      intro b
      by_cases hb : b.val = 0
      · simp only [hb, ite_true]
        have hdelta_c : ∀ (c : Rat) (m : Nat) (hm : 0 < m),
            sumRange (fun i => if _ : i < m then (if i = 0 then c else 0) else 0) m = c := by
          intro c m hm
          induction m with
          | zero => omega
          | succ j ihj =>
              by_cases hj : j = 0
              · subst hj; simp [sumRange]; grind
              · simp only [sumRange]
                have hgt : 0 < j := by omega
                have hprev : sumRange (fun i => if _ : i < j + 1 then (if i = 0 then c else 0) else 0) j =
                    sumRange (fun i => if _ : i < j then (if i = 0 then c else 0) else 0) j := by
                  apply sumRange_congr; intro i hi
                  have hi1 : i < j + 1 := Nat.lt_succ_of_lt hi
                  simp [hi, hi1]
                rw [hprev, ihj hgt]; simp [hj]; grind
        unfold sumFin
        have hcongr :
            sumRange (fun i => if h : i < n then
                Q ⟨0, by decide⟩ b * (H_int ⟨0, hn⟩ ⟨i, h⟩ : Rat) * ((1 : Int) : Rat) * x1 b ⟨i, h⟩
              else 0) n =
            sumRange (fun i => if _ : i < n then
                (if i = 0 then Q ⟨0, by decide⟩ b * (H_int ⟨0, hn⟩ ⟨0, hn⟩ : Rat) else 0)
              else 0) n := by
          apply sumRange_congr; intro i hi
          simp only [hi, dite_true, x1, hb, true_and]
          by_cases hi0 : i = 0
          · subst hi0; simp
          · simp [hi0]
        rw [hcongr, hdelta_c _ n hn]
      · simp only [hb, ite_false]
        have hz : ∀ v : Fin n,
            Q ⟨0, by decide⟩ b * (H_int ⟨0, hn⟩ v : Rat) * ((1 : Int) : Rat) * x1 b v = 0 := by
          intro v
          have hne : ¬ (b.val = 0 ∧ v.val = 0) := fun h => hb h.1
          simp only [x1, hne, ite_false]; grind
        rw [sumFin_congr hz, sumFin_const]; grind
    rw [sumFin_congr hinner_app]
    simp only [sumFin, sumRange]; grind
  refine ⟨x1, hsupp_x1, ?_, ?_, ?_⟩
  · have hinner_sum : ∀ b : Fin 5, sumFin (fun v : Fin n => x1 b v * x1 b v) =
        if b.val = 0 then 1 else 0 := by
      intro b
      by_cases hb : b.val = 0
      · simp only [hb, ite_true]
        have hdelta : ∀ (m : Nat) (hm : 0 < m),
            sumRange (fun i => if _ : i < m then (if i = 0 then (1 : Rat) else 0) else 0) m = 1 := by
          intro m hm
          induction m with
          | zero => omega
          | succ j ihj =>
              by_cases hj : j = 0
              · subst hj; simp [sumRange]; grind
              · simp only [sumRange]
                have hgt : 0 < j := by omega
                have hprev : sumRange (fun i => if _ : i < j + 1 then (if i = 0 then (1 : Rat) else 0) else 0) j =
                    sumRange (fun i => if _ : i < j then (if i = 0 then (1 : Rat) else 0) else 0) j := by
                  apply sumRange_congr; intro i hi
                  have hi1 : i < j + 1 := Nat.lt_succ_of_lt hi
                  simp [hi, hi1]
                rw [hprev, ihj hgt]
                simp [hj]; grind
        unfold sumFin
        have hcongr : sumRange (fun i => if h : i < n then x1 b ⟨i, h⟩ * x1 b ⟨i, h⟩ else 0) n =
            sumRange (fun i => if _ : i < n then (if i = 0 then (1 : Rat) else 0) else 0) n := by
          apply sumRange_congr; intro i hi
          simp only [hi, dite_true, x1, hb, true_and]
          split <;> simp
        rw [hcongr, hdelta n hn]
      · simp only [hb, ite_false]
        have hz : ∀ v : Fin n, x1 b v * x1 b v = 0 := by
          intro v
          have hne : ¬ (b.val = 0 ∧ v.val = 0) := fun h => hb h.1
          simp only [x1, hne, ite_false]; grind
        rw [sumFin_congr hz, sumFin_const]; simp
    rw [sumFin_congr hinner_sum]
    simp only [sumFin, sumRange]; grind
  · rw [happly_gen q5CircMat]
    have hq00 : q5CircMat ⟨0, by decide⟩ ⟨0, by decide⟩ = -(6 : Rat) / 11 := by
      simp [q5CircMat]
    have hh00 := hH_rat ⟨0, hn⟩ ⟨0, hn⟩
    rw [hq00]
    have hsq : (-(6 : Rat) / 11 * (H_int ⟨0, hn⟩ ⟨0, hn⟩ : Rat)) *
        (-(6 : Rat) / 11 * (H_int ⟨0, hn⟩ ⟨0, hn⟩ : Rat)) = (36 : Rat) / 121 := by
      have : (-(6 : Rat) / 11 * (H_int ⟨0, hn⟩ ⟨0, hn⟩ : Rat)) *
          (-(6 : Rat) / 11 * (H_int ⟨0, hn⟩ ⟨0, hn⟩ : Rat)) =
          ((-(6 : Rat) / 11) * (-(6 : Rat) / 11)) *
          ((H_int ⟨0, hn⟩ ⟨0, hn⟩ : Rat) * (H_int ⟨0, hn⟩ ⟨0, hn⟩ : Rat)) := by grind
      rw [this, hh00]; grind
    rw [hsq]
    have h5n_cast : ((5 * n : Nat) : Rat) = 5 * (n : Rat) := by simp [Rat.natCast_mul]
    rw [h5n_cast]
    have h5n_ne : 5 * (n : Rat) ≠ 0 := by grind
    have hc1 := Rat.div_mul_cancel (a := (1 : Rat)) hn_ne
    have hc2 := Rat.div_mul_cancel (a := (1 : Rat)) h5n_ne
    have hmul : (((1 : Rat) / (n : Rat)) * ((36 : Rat) / 121)) * (5 * (n : Rat)) =
        (((180 : Rat) / 121) * ((1 : Rat) / (5 * (n : Rat)))) * (5 * (n : Rat)) := by
      have hL : (((1 : Rat) / (n : Rat)) * ((36 : Rat) / 121)) * (5 * (n : Rat)) =
          (((1 : Rat) / (n : Rat)) * (n : Rat)) * ((36 : Rat) / 121 * 5) := by grind
      have hR : (((180 : Rat) / 121) * ((1 : Rat) / (5 * (n : Rat)))) * (5 * (n : Rat)) =
          ((180 : Rat) / 121) * (((1 : Rat) / (5 * (n : Rat))) * (5 * (n : Rat))) := by grind
      rw [hL, hR, hc1, hc2]; grind
    grind
  · rw [happly_gen (@idMat 5)]
    have hid00 : (@idMat 5) ⟨0, by decide⟩ ⟨0, by decide⟩ = 1 := by simp [idMat]
    have hh00 := hH_rat ⟨0, hn⟩ ⟨0, hn⟩
    rw [hid00]
    have hsq : ((1 : Rat) * (H_int ⟨0, hn⟩ ⟨0, hn⟩ : Rat)) *
        ((1 : Rat) * (H_int ⟨0, hn⟩ ⟨0, hn⟩ : Rat)) = 1 := by
      have : ((1 : Rat) * (H_int ⟨0, hn⟩ ⟨0, hn⟩ : Rat)) *
          ((1 : Rat) * (H_int ⟨0, hn⟩ ⟨0, hn⟩ : Rat)) =
          (H_int ⟨0, hn⟩ ⟨0, hn⟩ : Rat) * (H_int ⟨0, hn⟩ ⟨0, hn⟩ : Rat) := by grind
      rw [this, hh00]
    rw [hsq]
    have h5n_cast : ((5 * n : Nat) : Rat) = 5 * (n : Rat) := by simp [Rat.natCast_mul]
    rw [h5n_cast]
    have h5n_ne : 5 * (n : Rat) ≠ 0 := by grind
    have hc1 := Rat.div_mul_cancel (a := (1 : Rat)) hn_ne
    have hc2 := Rat.div_mul_cancel (a := (1 : Rat)) h5n_ne
    have hmul : (((1 : Rat) / (n : Rat)) * 1) * (5 * (n : Rat)) =
        ((5 : Rat) * ((1 : Rat) / (5 * (n : Rat)))) * (5 * (n : Rat)) := by
      have hL : (((1 : Rat) / (n : Rat)) * 1) * (5 * (n : Rat)) =
          (((1 : Rat) / (n : Rat)) * (n : Rat)) * 5 := by grind
      have hR : ((5 : Rat) * ((1 : Rat) / (5 * (n : Rat)))) * (5 * (n : Rat)) =
          5 * (((1 : Rat) / (5 * (n : Rat))) * (5 * (n : Rat))) := by grind
      rw [hL, hR, hc1, hc2]; grind
    grind

theorem thm6e_unsigned_dc_spike_collapse_negctrl
    {n : Nat} (hn : 0 < n)
    (H_int : Fin n → Fin n → Int)
    (hH0 : ∀ v : Fin n, H_int ⟨0, hn⟩ v = 1) :
    let u0 : Fin n := ⟨0, hn⟩
    let S1_3 : Fin 3 → Fin n → Int := fun _ _ => 1
    let x1_3 : Fin 3 → Fin n → Rat := fun _ _ => 1
    let S1_12 : Fin 12 → Fin n → Int := fun _ _ => 1
    let x1_12 : Fin 12 → Fin n → Rat := fun _ _ => 1
    (∀ a : Fin 3,
      factorizedUnnormApply q3Mat H_int S1_3 x1_3 a u0 = -(n : Rat) ∧
      (((1 : Rat) / (n : Rat)) *
        (factorizedUnnormApply q3Mat H_int S1_3 x1_3 a u0 *
         factorizedUnnormApply q3Mat H_int S1_3 x1_3 a u0)) / ((3 * n : Nat) : Rat) = (1 : Rat) / 3) ∧
    (factorizedUnnormApply (fun i j => (paleyH12Int i j : Rat)) H_int S1_12 x1_12 ⟨0, by decide⟩ u0 =
        (12 * (n : Rat)) ∧
      ((((1 : Rat) / 12) / (n : Rat)) *
        (factorizedUnnormApply (fun i j => (paleyH12Int i j : Rat)) H_int S1_12 x1_12 ⟨0, by decide⟩ u0 *
         factorizedUnnormApply (fun i j => (paleyH12Int i j : Rat)) H_int S1_12 x1_12 ⟨0, by decide⟩ u0)) /
        ((12 * n : Nat) : Rat) = 1) ∧
    (factorizedKurtosis paleyH12Sq (fun _ => (1 : Rat) / 12) (fun _ => (1 : Rat) / ((144 * n : Nat) : Rat)) =
        3 - (2 : Rat) / ((12 * n : Nat) : Rat) ∧
      factorizedKurtosis (matSq q3Mat) (fun _ => (1 : Rat) / 3) (fun _ => (1 : Rat) / ((9 * n : Nat) : Rat)) =
        3 - (22 : Rat) / ((27 * n : Nat) : Rat)) := by
  dsimp only
  have hn_pos : (0 : Rat) < (n : Rat) := rat_natCast_lt hn
  have hn_ne : (n : Rat) ≠ 0 := by grind
  have hH0_rat : ∀ v : Fin n, (H_int ⟨0, hn⟩ v : Rat) = 1 := by
    intro v; rw [hH0 v]; rfl
  refine ⟨?_, ?_, ?_⟩
  · intro a
    have happ : factorizedUnnormApply q3Mat H_int (fun _ _ => 1) (fun _ _ => 1) a ⟨0, hn⟩ = -(n : Rat) := by
      unfold factorizedUnnormApply
      have hinner : ∀ b : Fin 3,
          sumFin (fun v : Fin n => q3Mat a b * (H_int ⟨0, hn⟩ v : Rat) * ((1 : Int) : Rat) * 1) =
          (n : Rat) * q3Mat a b := by
        intro b
        have hc : ∀ v : Fin n,
            q3Mat a b * (H_int ⟨0, hn⟩ v : Rat) * ((1 : Int) : Rat) * 1 = q3Mat a b := by
          intro v; rw [hH0_rat v]; simp
        rw [sumFin_congr hc, sumFin_const]
      rw [sumFin_congr hinner, sumFin_mul_left]
      have hrow : sumFin (fun b : Fin 3 => q3Mat a b) = -1 := by
        match a with
        | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ => simp only [q3Mat, sumFin, sumRange]; grind
      rw [hrow]; grind
    refine ⟨happ, ?_⟩
    rw [happ]
    have h3n : ((3 * n : Nat) : Rat) = 3 * (n : Rat) := by simp [Rat.natCast_mul]
    rw [h3n]
    have h3n_ne : 3 * (n : Rat) ≠ 0 := by grind
    apply (rat_div_eq_iff h3n_ne).mpr
    have hc := Rat.div_mul_cancel (a := (1 : Rat)) hn_ne
    have hL : ((1 : Rat) / (n : Rat)) * (-(n : Rat) * -(n : Rat)) = (n : Rat) := by
      have : ((1 : Rat) / (n : Rat)) * (-(n : Rat) * -(n : Rat)) =
          (((1 : Rat) / (n : Rat)) * (n : Rat)) * (n : Rat) := by grind
      rw [this, hc]; grind
    rw [hL]; grind
  · have happ12 :
        factorizedUnnormApply (fun i j => (paleyH12Int i j : Rat)) H_int
          (fun _ _ => 1) (fun _ _ => 1) ⟨0, by decide⟩ ⟨0, hn⟩ = 12 * (n : Rat) := by
      unfold factorizedUnnormApply
      have hinner : ∀ b : Fin 12,
          sumFin (fun v : Fin n => (paleyH12Int ⟨0, by decide⟩ b : Rat) * (H_int ⟨0, hn⟩ v : Rat) *
            ((1 : Int) : Rat) * 1) = (n : Rat) * (paleyH12Int ⟨0, by decide⟩ b : Rat) := by
        intro b
        have hc : ∀ v : Fin n,
            (paleyH12Int ⟨0, by decide⟩ b : Rat) * (H_int ⟨0, hn⟩ v : Rat) * ((1 : Int) : Rat) * 1 =
            (paleyH12Int ⟨0, by decide⟩ b : Rat) := by
          intro v; rw [hH0_rat v]; simp
        rw [sumFin_congr hc, sumFin_const]
      rw [sumFin_congr hinner, sumFin_mul_left]
      have hrow : sumFin (fun b : Fin 12 => (paleyH12Int ⟨0, by decide⟩ b : Rat)) = 12 := by
        have h1 : ∀ b : Fin 12, (paleyH12Int ⟨0, by decide⟩ b : Rat) = 1 := by
          intro b; simp [paleyH12Int]
        rw [sumFin_congr h1, sumFin_const]; grind
      rw [hrow]; grind
    refine ⟨happ12, ?_⟩
    rw [happ12]
    have h12n : ((12 * n : Nat) : Rat) = 12 * (n : Rat) := by simp [Rat.natCast_mul]
    rw [h12n]
    have h12n_ne : 12 * (n : Rat) ≠ 0 := by grind
    apply (rat_div_eq_iff h12n_ne).mpr
    have hc := Rat.div_mul_cancel (a := (1 : Rat) / 12) hn_ne
    have hL : (((1 : Rat) / 12) / (n : Rat)) * (12 * (n : Rat) * (12 * (n : Rat))) = 12 * (n : Rat) := by
      have : (((1 : Rat) / 12) / (n : Rat)) * (12 * (n : Rat) * (12 * (n : Rat))) =
          ((((1 : Rat) / 12) / (n : Rat)) * (n : Rat)) * (144 * (n : Rat)) := by grind
      rw [this, hc]; grind
    rw [hL]; grind
  · constructor
    · unfold factorizedKurtosis paleyH12Sq
      have hp : ∀ a : Fin 12, sumFin (fun _ : Fin 12 => ((1 : Rat) / 12) * ((1 : Rat) / 12)) = (1 : Rat) / 12 := by
        intro a; rw [sumFin_const]; have h12 : ((12 : Nat) : Rat) = 12 := rfl; rw [h12]; grind
      have h1 : sumFin (fun a : Fin 12 =>
          sumFin (fun _ : Fin 12 => ((1 : Rat) / 12) * ((1 : Rat) / 12)) *
          sumFin (fun _ : Fin 12 => ((1 : Rat) / 12) * ((1 : Rat) / 12))) = (1 : Rat) / 12 := by
        rw [sumFin_congr (fun a => by rw [hp a]), sumFin_const]
        have h12 : ((12 : Nat) : Rat) = 12 := rfl; rw [h12]; grind
      have h2 : sumFin (fun b : Fin 12 =>
          matCol4Norm (fun _ _ : Fin 12 => (1 : Rat) / 12) b * ((1 : Rat) / ((144 * n : Nat) : Rat))) =
          (1 : Rat) / ((144 * n : Nat) : Rat) := by
        have hc : ∀ b : Fin 12, matCol4Norm (fun _ _ : Fin 12 => (1 : Rat) / 12) b = (1 : Rat) / 12 := by
          intro b; unfold matCol4Norm; rw [sumFin_const]
          have h12 : ((12 : Nat) : Rat) = 12 := rfl; rw [h12]; grind
        rw [sumFin_congr (fun b => by rw [hc b]), sumFin_const]
        have h12 : ((12 : Nat) : Rat) = 12 := rfl; rw [h12]; grind
      rw [h1, h2]
      have h144 : ((144 * n : Nat) : Rat) = 144 * (n : Rat) := by simp [Rat.natCast_mul]
      have h12n : ((12 * n : Nat) : Rat) = 12 * (n : Rat) := by simp [Rat.natCast_mul]
      rw [h144, h12n]
      have h144_ne : 144 * (n : Rat) ≠ 0 := by grind
      have h12n_ne : 12 * (n : Rat) ≠ 0 := by grind
      have hdiv : ((12 : Nat) : Rat) * 2 * ((1 : Rat) / (144 * (n : Rat))) =
          (2 : Rat) / (12 * (n : Rat)) := by
        symm
        apply (rat_div_eq_iff h12n_ne).mpr
        have hc := Rat.div_mul_cancel (a := (1 : Rat)) h144_ne
        have : ((12 : Nat) : Rat) * 2 * ((1 : Rat) / (144 * (n : Rat))) * (12 * (n : Rat)) =
            2 * (((1 : Rat) / (144 * (n : Rat))) * (144 * (n : Rat))) := by
          have h12r : ((12 : Nat) : Rat) = 12 := rfl
          rw [h12r]; grind
        rw [this, hc]; grind
      have h12r : ((12 : Nat) : Rat) = 12 := rfl
      grind
    · unfold factorizedKurtosis
      have hp : ∀ a : Fin 3, sumFin (fun b : Fin 3 => matSq q3Mat a b * ((1 : Rat) / 3)) = (1 : Rat) / 3 := by
        intro a; match a with
        | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ => simp only [matSq, q3Mat, sumFin, sumRange]; grind
      have h1 : sumFin (fun a : Fin 3 =>
          sumFin (fun b : Fin 3 => matSq q3Mat a b * ((1 : Rat) / 3)) *
          sumFin (fun b : Fin 3 => matSq q3Mat a b * ((1 : Rat) / 3))) = (1 : Rat) / 3 := by
        rw [sumFin_congr (fun a => by rw [hp a]), sumFin_const]
        have h3 : ((3 : Nat) : Rat) = 3 := rfl; rw [h3]; grind
      have h2 : sumFin (fun b : Fin 3 =>
          matCol4Norm (matSq q3Mat) b * ((1 : Rat) / ((9 * n : Nat) : Rat))) =
          ((11 : Rat) / 9) * ((1 : Rat) / ((9 * n : Nat) : Rat)) := by
        rw [sumFin_congr (fun b => by rw [q3Mat_col4 b]), sumFin_const]
        have h3 : ((3 : Nat) : Rat) = 3 := rfl; rw [h3]; grind
      rw [h1, h2]
      have h9n : ((9 * n : Nat) : Rat) = 9 * (n : Rat) := by simp [Rat.natCast_mul]
      have h27n : ((27 * n : Nat) : Rat) = 27 * (n : Rat) := by simp [Rat.natCast_mul]
      rw [h9n, h27n]
      have h9n_ne : 9 * (n : Rat) ≠ 0 := by grind
      have h27n_ne : 27 * (n : Rat) ≠ 0 := by grind
      have hdiv : 2 * ((3 : Nat) : Rat) * (((11 : Rat) / 9) * ((1 : Rat) / (9 * (n : Rat)))) =
          (22 : Rat) / (27 * (n : Rat)) := by
        symm
        apply (rat_div_eq_iff h27n_ne).mpr
        have hc := Rat.div_mul_cancel (a := (1 : Rat)) h9n_ne
        have : 2 * ((3 : Nat) : Rat) * (((11 : Rat) / 9) * ((1 : Rat) / (9 * (n : Rat)))) * (27 * (n : Rat)) =
            22 * (((1 : Rat) / (9 * (n : Rat))) * (9 * (n : Rat))) := by
          have h3r : ((3 : Nat) : Rat) = 3 := rfl
          rw [h3r]; grind
        rw [this, hc]; grind
      have h3r : ((3 : Nat) : Rat) = 3 := rfl
      grind

end StealPivots
