/-
  KVMemoryProofs.lean
  ===================
  Pure-kernel Lean 4.36 machine-checked proofs for all 24 frozen theorems in
  `KVMemorySpec.lean` (Wave 2 Lean 4 Formalization Suite 1 — Open-Math Clusters
  4 & 5: KV & Memory Barriers, ticket `fs-ohy7`).

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import KVMemoryDefs
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Prod

open scoped BigOperators

/-! ### Shared Elementary Helpers (All Pure Kernel, Zero Extra Dependencies) -/

private lemma sum_div_eq {ι : Type*} (s : Finset ι) (f : ι → ℝ) (a : ℝ) :
    (∑ i ∈ s, f i) / a = ∑ i ∈ s, f i / a := by
  simp_rw [div_eq_mul_inv, Finset.sum_mul]

private lemma two_rpow_sq (x : ℝ) : ((2 : ℝ) ^ x) ^ 2 = (2 : ℝ) ^ (2 * x) := by
  rw [← Real.rpow_natCast ((2 : ℝ) ^ x) 2, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
  push_cast
  ring_nf

private lemma four_rpow_eq_two_rpow (x : ℝ) : (4 : ℝ) ^ x = (2 : ℝ) ^ (2 * x) := by
  have h4 : (4 : ℝ) = (2 : ℝ) ^ (2 : ℝ) := by rw [Real.rpow_two]; norm_num
  rw [h4, ← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]

private lemma quantSigma_pos {σ0 b : ℝ} (hσ0 : 0 < σ0) : 0 < quantSigma σ0 b := by
  unfold quantSigma
  exact mul_pos hσ0 (Real.rpow_pos_of_pos (by norm_num) (-b))

private lemma quantSigma_sq (σ0 b : ℝ) :
    (quantSigma σ0 b) ^ 2 = σ0 ^ 2 * (4 : ℝ) ^ (-b) := by
  unfold quantSigma
  rw [mul_pow, two_rpow_sq, four_rpow_eq_two_rpow]

private lemma quantSigma_ratio (σ0 b₁ b₂ : ℝ) :
    quantSigma σ0 b₁ = (2 : ℝ) ^ (b₂ - b₁) * quantSigma σ0 b₂ := by
  unfold quantSigma
  have h : (2 : ℝ) ^ (-b₁) = (2 : ℝ) ^ (b₂ - b₁) * (2 : ℝ) ^ (-b₂) := by
    rw [← Real.rpow_add (by norm_num : (0 : ℝ) < 2)]
    ring_nf
  rw [h]; ring

private lemma quantSigma_sq_ratio (σ0 b₁ b₂ : ℝ) :
    (quantSigma σ0 b₁) ^ 2 = (2 : ℝ) ^ (2 * (b₂ - b₁)) * (quantSigma σ0 b₂) ^ 2 := by
  rw [quantSigma_ratio σ0 b₁ b₂, mul_pow, two_rpow_sq]

private lemma exp_strict_convex_comb {u v t : ℝ} (huv : u < v) (ht0 : 0 < t) (ht1 : t < 1) :
    Real.exp (t * u + (1 - t) * v) < t * Real.exp u + (1 - t) * Real.exp v := by
  set m := t * u + (1 - t) * v
  have h1 : (u - m) + 1 < Real.exp (u - m) := Real.add_one_lt_exp (by nlinarith)
  have h2 : (v - m) + 1 < Real.exp (v - m) := Real.add_one_lt_exp (by nlinarith)
  have hsum : 1 < t * Real.exp (u - m) + (1 - t) * Real.exp (v - m) := by nlinarith
  have hm_pos : 0 < Real.exp m := Real.exp_pos m
  have hmul : Real.exp m < Real.exp m * (t * Real.exp (u - m) + (1 - t) * Real.exp (v - m)) := by
    nlinarith
  have hu : Real.exp m * Real.exp (u - m) = Real.exp u := by
    rw [← Real.exp_add]; ring_nf
  have hv : Real.exp m * Real.exp (v - m) = Real.exp v := by
    rw [← Real.exp_add]; ring_nf
  have hrhs : Real.exp m * (t * Real.exp (u - m) + (1 - t) * Real.exp (v - m)) =
      t * Real.exp u + (1 - t) * Real.exp v := by
    calc Real.exp m * (t * Real.exp (u - m) + (1 - t) * Real.exp (v - m))
        = t * (Real.exp m * Real.exp (u - m)) + (1 - t) * (Real.exp m * Real.exp (v - m)) := by
          ring
      _ = t * Real.exp u + (1 - t) * Real.exp v := by rw [hu, hv]
  linarith

private lemma fin_cauchy_schwarz {L : ℕ} (f g : Fin L → ℝ) :
    (∑ i : Fin L, f i * g i) ^ 2 ≤ (∑ i : Fin L, (f i) ^ 2) * (∑ i : Fin L, (g i) ^ 2) := by
  have hnn : 0 ≤ ∑ i : Fin L, ∑ j : Fin L, (f i * g j - f j * g i) ^ 2 :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg _
  have hexp : ∑ i : Fin L, ∑ j : Fin L, (f i * g j - f j * g i) ^ 2 =
      2 * ((∑ i : Fin L, (f i) ^ 2) * (∑ j : Fin L, (g j) ^ 2) -
           (∑ i : Fin L, f i * g i) ^ 2) := by
    have hterm : ∀ i j : Fin L, (f i * g j - f j * g i) ^ 2 =
        (f i) ^ 2 * (g j) ^ 2 + (f j) ^ 2 * (g i) ^ 2 - 2 * (f i * g i) * (f j * g j) := by
      intro i j; ring
    simp_rw [hterm, Finset.sum_sub_distrib, Finset.sum_add_distrib]
    have h1 : ∑ i : Fin L, ∑ j : Fin L, (f i) ^ 2 * (g j) ^ 2 =
        (∑ i : Fin L, (f i) ^ 2) * (∑ j : Fin L, (g j) ^ 2) := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← Finset.mul_sum]
    have h2 : ∑ i : Fin L, ∑ j : Fin L, (f j) ^ 2 * (g i) ^ 2 =
        (∑ i : Fin L, (f i) ^ 2) * (∑ j : Fin L, (g j) ^ 2) := by
      rw [Finset.sum_comm]
      exact h1
    have h3 : ∑ i : Fin L, ∑ j : Fin L, 2 * (f i * g i) * (f j * g j) =
        2 * (∑ i : Fin L, f i * g i) ^ 2 := by
      have h3a : ∀ i : Fin L, ∑ j : Fin L, 2 * (f i * g i) * (f j * g j) =
          (2 * (f i * g i)) * (∑ j : Fin L, f j * g j) := fun i => by rw [← Finset.mul_sum]
      simp_rw [h3a, ← Finset.sum_mul, ← Finset.mul_sum]
      ring
    rw [h1, h2, h3]; ring
  linarith

private lemma gibbs_ineq_finset {α : Type*} (s : Finset α) (p q : α → ℝ)
    (hp_nn : ∀ x ∈ s, 0 ≤ p x) (hp_sum : ∑ x ∈ s, p x = 1)
    (hq_pos : ∀ x ∈ s, 0 < q x) (hq_sum : ∑ x ∈ s, q x ≤ 1) :
    ∑ x ∈ s, p x * Real.log (q x) ≤ ∑ x ∈ s, p x * Real.log (p x) := by
  have hpt : ∀ x ∈ s, p x * Real.log (q x) - p x * Real.log (p x) ≤ q x - p x := by
    intro x hx
    have hqx : 0 < q x := hq_pos x hx
    rcases eq_or_lt_of_le (hp_nn x hx) with hpx0 | hpx_pos
    · rw [← hpx0]; simp; linarith
    · have hdiv : 0 < q x / p x := div_pos hqx hpx_pos
      have hlog := Real.log_le_sub_one_of_pos hdiv
      rw [Real.log_div (ne_of_gt hqx) (ne_of_gt hpx_pos)] at hlog
      have hmul := mul_le_mul_of_nonneg_left hlog (le_of_lt hpx_pos)
      have hcancel : p x * (q x / p x - 1) = q x - p x := by field_simp
      linarith
  have hsum : ∑ x ∈ s, (p x * Real.log (q x) - p x * Real.log (p x)) ≤
      ∑ x ∈ s, (q x - p x) := Finset.sum_le_sum hpt
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, hp_sum] at hsum
  linarith

private lemma neg_sum_mul_log_le_log_card {α : Type*} (s : Finset α) (p : α → ℝ)
    (hs : s.Nonempty) (hp_nn : ∀ x ∈ s, 0 ≤ p x) (hp_sum : ∑ x ∈ s, p x = 1) :
    -(∑ x ∈ s, p x * Real.log (p x)) ≤ Real.log (s.card : ℝ) := by
  have hcard_pos : (0 : ℝ) < (s.card : ℝ) := Nat.cast_pos.mpr hs.card_pos
  have hg := gibbs_ineq_finset s p (fun _ => 1 / (s.card : ℝ)) hp_nn hp_sum
    (fun _ _ => div_pos one_pos hcard_pos)
    (by rw [Finset.sum_const, nsmul_eq_mul]; field_simp; linarith)
  have hlhs : ∑ x ∈ s, p x * Real.log (1 / (s.card : ℝ)) = -Real.log (s.card : ℝ) := by
    rw [← Finset.sum_mul, hp_sum, one_mul, one_div, Real.log_inv]
  linarith

private lemma scaled_entropy_le {α : Type*} (s : Finset α) (p : α → ℝ)
    (hs : s.Nonempty) (hp_nn : ∀ x ∈ s, 0 ≤ p x) :
    -(∑ x ∈ s, p x * Real.log (p x)) ≤
      -((∑ x ∈ s, p x) * Real.log (∑ x ∈ s, p x)) +
        (∑ x ∈ s, p x) * Real.log (s.card : ℝ) := by
  set M := ∑ x ∈ s, p x
  have hM_nn : 0 ≤ M := Finset.sum_nonneg hp_nn
  rcases eq_or_lt_of_le hM_nn with hM0 | hM_pos
  · have hzero : ∀ x ∈ s, p x = 0 := by
      intro x hx
      by_contra hne
      have hpos : 0 < p x := lt_of_le_of_ne (hp_nn x hx) (Ne.symm hne)
      have hle : p x ≤ ∑ y ∈ s, p y :=
        Finset.single_le_sum (fun y hy => hp_nn y hy) hx
      linarith
    have hsum0 : ∑ x ∈ s, p x * Real.log (p x) = 0 :=
      Finset.sum_eq_zero fun x hx => by rw [hzero x hx, zero_mul]
    rw [hsum0, ← hM0]; simp
  · set q : α → ℝ := fun x => p x / M
    have hq_nn : ∀ x ∈ s, 0 ≤ q x := fun x hx => div_nonneg (hp_nn x hx) (le_of_lt hM_pos)
    have hq_sum : ∑ x ∈ s, q x = 1 := by
      dsimp only [q]
      rw [← sum_div_eq, div_self (ne_of_gt hM_pos)]
    have hce := neg_sum_mul_log_le_log_card s q hs hq_nn hq_sum
    have hmul := mul_le_mul_of_nonneg_left hce (le_of_lt hM_pos)
    have hexp : M * ∑ x ∈ s, q x * Real.log (q x) =
        (∑ x ∈ s, p x * Real.log (p x)) - M * Real.log M := by
      rw [Finset.mul_sum]
      have hpt : ∀ x ∈ s, M * (q x * Real.log (q x)) =
          p x * Real.log (p x) - p x * Real.log M := by
        intro x hx
        dsimp only [q]
        rcases eq_or_lt_of_le (hp_nn x hx) with hpx0 | hpx_pos
        · rw [← hpx0]; simp
        · rw [Real.log_div (ne_of_gt hpx_pos) (ne_of_gt hM_pos)]
          have hMne : M ≠ 0 := ne_of_gt hM_pos
          field_simp [hMne]
      rw [Finset.sum_congr rfl hpt, Finset.sum_sub_distrib, ← Finset.sum_mul]
    linarith

private lemma mul_log_convex {x y t : ℝ}
    (hx : 0 ≤ x) (hy : 0 ≤ y) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    ((1 - t) * x + t * y) * Real.log ((1 - t) * x + t * y) ≤
      (1 - t) * (x * Real.log x) + t * (y * Real.log y) := by
  set z := (1 - t) * x + t * y
  have hz_nn : 0 ≤ z := by nlinarith
  rcases eq_or_lt_of_le hz_nn with hz0 | hz_pos
  · have h1 : (1 - t) * x = 0 := by nlinarith
    have h2 : t * y = 0 := by nlinarith
    have hr1 : (1 - t) * (x * Real.log x) = 0 := by
      rw [← mul_assoc, h1, zero_mul]
    have hr2 : t * (y * Real.log y) = 0 := by
      rw [← mul_assoc, h2, zero_mul]
    rw [← hz0, hr1, hr2]; simp
  · have hbound : ∀ u : ℝ, 0 ≤ u → u * Real.log z + u - z ≤ u * Real.log u := by
      intro u hu
      rcases eq_or_lt_of_le hu with hu0 | hu_pos
      · rw [← hu0]; simp; linarith
      · have hlog := Real.log_le_sub_one_of_pos (div_pos hz_pos hu_pos)
        rw [Real.log_div (ne_of_gt hz_pos) (ne_of_gt hu_pos)] at hlog
        have hm := mul_le_mul_of_nonneg_left hlog (le_of_lt hu_pos)
        have hc : u * (z / u - 1) = z - u := by field_simp
        linarith
    have hbx := hbound x hx
    have hby := hbound y hy
    have h1 := mul_le_mul_of_nonneg_left hbx (by linarith : 0 ≤ 1 - t)
    have h2 := mul_le_mul_of_nonneg_left hby ht0
    nlinarith

private lemma binaryKL_nonneg {a q : ℝ} (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (hq0 : 0 < q) (hq1 : q < 1) :
    0 ≤ binaryKL a q := by
  unfold binaryKL
  have h1 : a * Real.log q ≤ a * Real.log a + (q - a) := by
    rcases eq_or_lt_of_le ha0 with ha0' | ha_pos
    · rw [← ha0']; simp; linarith
    · have hl := Real.log_le_sub_one_of_pos (div_pos hq0 ha_pos)
      rw [Real.log_div (ne_of_gt hq0) (ne_of_gt ha_pos)] at hl
      have hm := mul_le_mul_of_nonneg_left hl (le_of_lt ha_pos)
      have hc : a * (q / a - 1) = q - a := by field_simp
      linarith
  have h2 : (1 - a) * Real.log (1 - q) ≤ (1 - a) * Real.log (1 - a) + ((1 - q) - (1 - a)) := by
    have h1a : 0 ≤ 1 - a := by linarith
    have h1q : 0 < 1 - q := by linarith
    rcases eq_or_lt_of_le h1a with h1a0 | h1a_pos
    · rw [← h1a0]; simp; linarith
    · have hl := Real.log_le_sub_one_of_pos (div_pos h1q h1a_pos)
      rw [Real.log_div (ne_of_gt h1q) (ne_of_gt h1a_pos)] at hl
      have hm := mul_le_mul_of_nonneg_left hl (le_of_lt h1a_pos)
      have hc : (1 - a) * ((1 - q) / (1 - a) - 1) = (1 - q) - (1 - a) := by field_simp
      linarith
  have ha_term : a * Real.log (a / q) = a * Real.log a - a * Real.log q := by
    rcases eq_or_lt_of_le ha0 with ha0' | ha_pos
    · rw [← ha0']; simp
    · rw [Real.log_div (ne_of_gt ha_pos) (ne_of_gt hq0)]; ring
  have h1a_term : (1 - a) * Real.log ((1 - a) / (1 - q)) =
      (1 - a) * Real.log (1 - a) - (1 - a) * Real.log (1 - q) := by
    have h1a : 0 ≤ 1 - a := by linarith
    rcases eq_or_lt_of_le h1a with h1a0 | h1a_pos
    · rw [← h1a0]; simp
    · rw [Real.log_div (ne_of_gt h1a_pos) (ne_of_gt (by linarith : 0 < 1 - q))]; ring
  rw [ha_term, h1a_term]
  linarith

private lemma binaryKL_mono_right {q a b : ℝ}
    (hq0 : 0 < q) (hq1 : q < 1) (hqa : q ≤ a) (hab : a ≤ b) (hb1 : b ≤ 1) :
    binaryKL a q ≤ binaryKL b q := by
  rcases eq_or_lt_of_le (hqa.trans hab) with hqb_eq | hqb_lt
  · have ha_eq : a = b := by linarith
    rw [ha_eq]
  · set t := (a - q) / (b - q)
    have hbq_pos : 0 < b - q := by linarith
    have ht0 : 0 ≤ t := div_nonneg (by linarith) (le_of_lt hbq_pos)
    have ht1 : t ≤ 1 := (div_le_one hbq_pos).mpr (by linarith)
    have ha_comb : a = (1 - t) * q + t * b := by dsimp only [t]; field_simp; ring
    have h1a_comb : 1 - a = (1 - t) * (1 - q) + t * (1 - b) := by linarith
    have hc1 := mul_log_convex (le_of_lt hq0) (by linarith : 0 ≤ b) ht0 ht1
    have hc2 := mul_log_convex (by linarith : 0 ≤ 1 - q) (by linarith : 0 ≤ 1 - b) ht0 ht1
    rw [← ha_comb] at hc1
    rw [← h1a_comb] at hc2
    have hsplit : ∀ x : ℝ, 0 ≤ x → x ≤ 1 →
        binaryKL x q = x * Real.log x + (1 - x) * Real.log (1 - x) -
          x * Real.log q - (1 - x) * Real.log (1 - q) := by
      intro x hx0 hx1
      unfold binaryKL
      have ht_x : x * Real.log (x / q) = x * Real.log x - x * Real.log q := by
        rcases eq_or_lt_of_le hx0 with hx0' | hx_pos
        · rw [← hx0']; simp
        · rw [Real.log_div (ne_of_gt hx_pos) (ne_of_gt hq0)]; ring
      have ht_1x : (1 - x) * Real.log ((1 - x) / (1 - q)) =
          (1 - x) * Real.log (1 - x) - (1 - x) * Real.log (1 - q) := by
        have h1x : 0 ≤ 1 - x := by linarith
        rcases eq_or_lt_of_le h1x with h1x0 | h1x_pos
        · rw [← h1x0]; simp
        · rw [Real.log_div (ne_of_gt h1x_pos) (ne_of_gt (by linarith : 0 < 1 - q))]; ring
      rw [ht_x, ht_1x]; ring
    have hka := hsplit a (by linarith) (by linarith)
    have hkb := hsplit b (by linarith) hb1
    have hkq : binaryKL q q = 0 := by
      unfold binaryKL
      rw [div_self (ne_of_gt hq0), div_self (ne_of_gt (by linarith : 0 < 1 - q)), Real.log_one]
      ring
    have hkq_exp := hsplit q (le_of_lt hq0) (le_of_lt hq1)
    have hconv : binaryKL a q ≤ (1 - t) * binaryKL q q + t * binaryKL b q := by
      rw [hka, hkb, hkq_exp]
      have hlin1 : a * Real.log q = (1 - t) * (q * Real.log q) + t * (b * Real.log q) := by
        rw [ha_comb]; ring
      have hlin2 : (1 - a) * Real.log (1 - q) =
          (1 - t) * ((1 - q) * Real.log (1 - q)) + t * ((1 - b) * Real.log (1 - q)) := by
        rw [h1a_comb]; ring
      linarith
    have hkb_nn : 0 ≤ binaryKL b q := binaryKL_nonneg (by linarith) hb1 hq0 hq1
    rw [hkq] at hconv
    nlinarith

private lemma binaryEntropyNat_jensen {ι : Type*} [Fintype ι]
    (w e : ι → ℝ) (hw_nn : ∀ j, 0 ≤ w j) (hw_sum : ∑ j, w j = 1)
    (he0 : ∀ j, 0 ≤ e j) (he1 : ∀ j, e j ≤ 1) :
    ∑ j : ι, w j * binaryEntropyNat (e j) ≤ binaryEntropyNat (∑ j : ι, w j * e j) := by
  set P := ∑ j : ι, w j * e j
  have hP0 : 0 ≤ P := Finset.sum_nonneg fun j _ => mul_nonneg (hw_nn j) (he0 j)
  have hP1 : P ≤ 1 := by
    calc P = ∑ j : ι, w j * e j := rfl
      _ ≤ ∑ j : ι, w j * 1 := Finset.sum_le_sum fun j _ =>
          mul_le_mul_of_nonneg_left (he1 j) (hw_nn j)
      _ = 1 := by simp [hw_sum]
  rcases eq_or_lt_of_le hP0 with hP_zero | hP_pos
  · have hterm0 : ∀ j : ι, w j * binaryEntropyNat (e j) = 0 := by
      intro j
      rcases eq_or_lt_of_le (hw_nn j) with hw0 | hw_pos
      · rw [← hw0, zero_mul]
      · have hle : w j * e j ≤ P :=
          Finset.single_le_sum (fun i _ => mul_nonneg (hw_nn i) (he0 i)) (Finset.mem_univ j)
        have hej0 : e j = 0 := by nlinarith [he0 j]
        rw [hej0]; unfold binaryEntropyNat; simp
    rw [Finset.sum_eq_zero fun j _ => hterm0 j, ← hP_zero]
    unfold binaryEntropyNat; simp
  · rcases eq_or_lt_of_le hP1 with hP_one | hP_lt1
    · have hterm0 : ∀ j : ι, w j * binaryEntropyNat (e j) = 0 := by
        intro j
        rcases eq_or_lt_of_le (hw_nn j) with hw0 | hw_pos
        · rw [← hw0, zero_mul]
        · have hdiff : ∑ i : ι, w i * (1 - e i) = 0 := by
            simp_rw [mul_sub, mul_one, Finset.sum_sub_distrib, hw_sum]
            linarith
          have hle : w j * (1 - e j) ≤ ∑ i : ι, w i * (1 - e i) :=
            Finset.single_le_sum (fun i _ => mul_nonneg (hw_nn i) (by linarith [he1 i]))
              (Finset.mem_univ j)
          have hej1 : e j = 1 := by nlinarith [he1 j]
          rw [hej1]; unfold binaryEntropyNat; simp
      rw [Finset.sum_eq_zero fun j _ => hterm0 j, hP_one]
      unfold binaryEntropyNat; simp
    · have hpt : ∀ j : ι,
          binaryEntropyNat (e j) ≤ -(e j * Real.log P) - (1 - e j) * Real.log (1 - P) := by
        intro j
        have hkl := binaryKL_nonneg (he0 j) (he1 j) hP_pos hP_lt1
        unfold binaryKL at hkl
        unfold binaryEntropyNat
        have ht1 : e j * Real.log (e j / P) = e j * Real.log (e j) - e j * Real.log P := by
          rcases eq_or_lt_of_le (he0 j) with h0 | hp
          · rw [← h0]; simp
          · rw [Real.log_div (ne_of_gt hp) (ne_of_gt hP_pos)]; ring
        have ht2 : (1 - e j) * Real.log ((1 - e j) / (1 - P)) =
            (1 - e j) * Real.log (1 - e j) - (1 - e j) * Real.log (1 - P) := by
          have h1e : 0 ≤ 1 - e j := by linarith [he1 j]
          rcases eq_or_lt_of_le h1e with h0 | hp
          · rw [← h0]; simp
          · rw [Real.log_div (ne_of_gt hp) (ne_of_gt (by linarith : 0 < 1 - P))]; ring
        linarith
      calc ∑ j : ι, w j * binaryEntropyNat (e j)
          ≤ ∑ j : ι, w j * (-(e j * Real.log P) - (1 - e j) * Real.log (1 - P)) :=
            Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hpt j) (hw_nn j)
        _ = binaryEntropyNat P := by
            unfold binaryEntropyNat
            have hrw : ∀ j : ι, w j * (-(e j * Real.log P) - (1 - e j) * Real.log (1 - P)) =
                -(w j * e j) * Real.log P - (w j - w j * e j) * Real.log (1 - P) := by
              intro j; ring
            simp_rw [hrw, Finset.sum_sub_distrib, ← Finset.sum_mul, Finset.sum_neg_distrib,
              Finset.sum_sub_distrib, hw_sum]
            dsimp only [P]; ring

/-! ### Group 1: Cluster 4B — Half-Bit KV Distractor-Floor Impossibility & Linear/KL Thresholds -/

theorem thm_4b_half_bit_variance_impossibility
    (σ_bar b_lo b_bar σ_hi σ_lo : ℝ)
    (hσ_bar : 0 < σ_bar) (hσ_hi : 0 ≤ σ_hi)
    (hσ_lo : σ_lo = (2 : ℝ) ^ (b_bar - b_lo) * σ_bar)
    (hgap : (1 / 2 : ℝ) ≤ b_bar - b_lo) :
    2 * σ_bar ^ 2 ≤ σ_lo ^ 2 ∧
    2 * σ_bar ^ 2 ≤ σ_hi ^ 2 + σ_lo ^ 2 ∧
    (0 < σ_hi → 2 * σ_bar ^ 2 < σ_hi ^ 2 + σ_lo ^ 2) ∧
    ((1 / 2 : ℝ) < b_bar - b_lo → 2 * σ_bar ^ 2 < σ_hi ^ 2 + σ_lo ^ 2) ∧
    (σ_hi = 0 ∧ b_bar - b_lo = (1 / 2 : ℝ) → 2 * σ_bar ^ 2 = σ_hi ^ 2 + σ_lo ^ 2) ∧
    (∀ Δ : ℝ, 0 < Δ → (0 < σ_hi ∨ (1 / 2 : ℝ) < b_bar - b_lo) →
      Δ / Real.sqrt (σ_hi ^ 2 + σ_lo ^ 2) < Δ / (Real.sqrt 2 * σ_bar)) := by
  have _ := hσ_hi
  have hσ_sq_pos : 0 < σ_bar ^ 2 := sq_pos_of_pos hσ_bar
  have hlo_sq : σ_lo ^ 2 = (2 : ℝ) ^ (2 * (b_bar - b_lo)) * σ_bar ^ 2 := by
    rw [hσ_lo, mul_pow, two_rpow_sq]
  have h2le : (2 : ℝ) ≤ (2 : ℝ) ^ (2 * (b_bar - b_lo)) := by
    calc (2 : ℝ) = (2 : ℝ) ^ (1 : ℝ) := (Real.rpow_one 2).symm
      _ ≤ (2 : ℝ) ^ (2 * (b_bar - b_lo)) :=
        Real.rpow_le_rpow_of_exponent_le (by norm_num) (by linarith)
  have h1 : 2 * σ_bar ^ 2 ≤ σ_lo ^ 2 := by rw [hlo_sq]; nlinarith
  have h2 : 2 * σ_bar ^ 2 ≤ σ_hi ^ 2 + σ_lo ^ 2 := by nlinarith [sq_nonneg σ_hi]
  have h3 : 0 < σ_hi → 2 * σ_bar ^ 2 < σ_hi ^ 2 + σ_lo ^ 2 := fun h => by
    nlinarith [sq_pos_of_pos h]
  have h4 : (1 / 2 : ℝ) < b_bar - b_lo → 2 * σ_bar ^ 2 < σ_hi ^ 2 + σ_lo ^ 2 := fun hlt => by
    have h2lt : (2 : ℝ) < (2 : ℝ) ^ (2 * (b_bar - b_lo)) := by
      calc (2 : ℝ) = (2 : ℝ) ^ (1 : ℝ) := (Real.rpow_one 2).symm
        _ < (2 : ℝ) ^ (2 * (b_bar - b_lo)) :=
          Real.rpow_lt_rpow_of_exponent_lt (by norm_num) (by linarith)
    rw [hlo_sq]; nlinarith [sq_nonneg σ_hi]
  have h4b : σ_hi = 0 ∧ b_bar - b_lo = (1 / 2 : ℝ) → 2 * σ_bar ^ 2 = σ_hi ^ 2 + σ_lo ^ 2 := by
    rintro ⟨h0, hhalf⟩
    rw [h0, hlo_sq, hhalf, show (2 * (1 / 2 : ℝ)) = (1 : ℝ) by norm_num, Real.rpow_one]
    ring
  have h5 : ∀ Δ : ℝ, 0 < Δ → (0 < σ_hi ∨ (1 / 2 : ℝ) < b_bar - b_lo) →
      Δ / Real.sqrt (σ_hi ^ 2 + σ_lo ^ 2) < Δ / (Real.sqrt 2 * σ_bar) := by
    intro Δ hΔ hor
    have hstrict : 2 * σ_bar ^ 2 < σ_hi ^ 2 + σ_lo ^ 2 := hor.elim h3 h4
    have hden_pos : 0 < Real.sqrt 2 * σ_bar := mul_pos (Real.sqrt_pos.mpr (by norm_num)) hσ_bar
    have hden_eq : Real.sqrt (2 * σ_bar ^ 2) = Real.sqrt 2 * σ_bar := by
      rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2), Real.sqrt_sq (le_of_lt hσ_bar)]
    have hsqrt_lt : Real.sqrt 2 * σ_bar < Real.sqrt (σ_hi ^ 2 + σ_lo ^ 2) := by
      rw [← hden_eq]
      exact Real.sqrt_lt_sqrt (by positivity) hstrict
    exact div_lt_div_of_pos_left hΔ hden_pos hsqrt_lt
  exact ⟨h1, h2, h3, h4, h4b, h5⟩

theorem thm_4b_two_tier_rate_impossibility
    (σ0 b_lo b_hi ρ b_bar : ℝ)
    (hσ0 : 0 < σ0)
    (hb_bar : b_bar = ρ * b_hi + (1 - ρ) * b_lo)
    (hgap : (1 / 2 : ℝ) ≤ ρ * (b_hi - b_lo)) :
    b_bar - b_lo = ρ * (b_hi - b_lo) ∧
    quantSigma σ0 b_lo = (2 : ℝ) ^ (b_bar - b_lo) * quantSigma σ0 b_bar ∧
    2 * (quantSigma σ0 b_bar) ^ 2 ≤ (quantSigma σ0 b_lo) ^ 2 ∧
    2 * (quantSigma σ0 b_bar) ^ 2 <
      (quantSigma σ0 b_hi) ^ 2 + (quantSigma σ0 b_lo) ^ 2 := by
  have hdiff : b_bar - b_lo = ρ * (b_hi - b_lo) := by linarith
  have hrat : quantSigma σ0 b_lo = (2 : ℝ) ^ (b_bar - b_lo) * quantSigma σ0 b_bar :=
    quantSigma_ratio σ0 b_lo b_bar
  have hσ_bar_pos : 0 < quantSigma σ0 b_bar := quantSigma_pos hσ0
  have hσ_hi_pos : 0 < quantSigma σ0 b_hi := quantSigma_pos hσ0
  have hmain := thm_4b_half_bit_variance_impossibility
    (quantSigma σ0 b_bar) b_lo b_bar (quantSigma σ0 b_hi) (quantSigma σ0 b_lo)
    hσ_bar_pos (le_of_lt hσ_hi_pos) hrat (by linarith)
  exact ⟨hdiff, hrat, hmain.1, hmain.2.2.1 hσ_hi_pos⟩

theorem thm_4b_integer_tier_corollaries (σ0 : ℝ) (hσ0 : 0 < σ0) :
    ((1 / 4 : ℝ) * 6 + (1 - 1 / 4 : ℝ) * 3 = (15 / 4 : ℝ) ∧
     2 * (quantSigma σ0 (15 / 4)) ^ 2 < (quantSigma σ0 3) ^ 2 ∧
     2 * (quantSigma σ0 (15 / 4)) ^ 2 <
       (quantSigma σ0 6) ^ 2 + (quantSigma σ0 3) ^ 2) ∧
    ((1 / 5 : ℝ) * 8 + (1 - 1 / 5 : ℝ) * 3 = 4 ∧
     (quantSigma σ0 3) ^ 2 = 4 * (quantSigma σ0 4) ^ 2 ∧
     (quantSigma σ0 8) ^ 2 + (quantSigma σ0 3) ^ 2 =
       (1025 / 256 : ℝ) * (quantSigma σ0 4) ^ 2 ∧
     2 * (quantSigma σ0 4) ^ 2 <
       (quantSigma σ0 8) ^ 2 + (quantSigma σ0 3) ^ 2) ∧
    ((1 / 4 : ℝ) * 5 + (1 - 1 / 4 : ℝ) * 3 = (7 / 2 : ℝ) ∧
     (quantSigma σ0 3) ^ 2 = 2 * (quantSigma σ0 (7 / 2)) ^ 2 ∧
     (quantSigma σ0 5) ^ 2 + (quantSigma σ0 3) ^ 2 =
       (17 / 8 : ℝ) * (quantSigma σ0 (7 / 2)) ^ 2 ∧
     2 * (quantSigma σ0 (7 / 2)) ^ 2 <
       (quantSigma σ0 5) ^ 2 + (quantSigma σ0 3) ^ 2) ∧
    ((1 / 10 : ℝ) * 6 + (1 - 1 / 10 : ℝ) * (15 / 4 : ℝ) = (159 / 40 : ℝ) ∧
     (quantSigma σ0 6) ^ 2 + (quantSigma σ0 (15 / 4)) ^ 2 <
       2 * (quantSigma σ0 (159 / 40)) ^ 2) := by
  -- Regime 1: (6, 3, rho=1/4) -> b_bar = 15/4
  have hc1 : (1 / 4 : ℝ) * 6 + (1 - 1 / 4 : ℝ) * 3 = (15 / 4 : ℝ) ∧
      2 * (quantSigma σ0 (15 / 4)) ^ 2 < (quantSigma σ0 3) ^ 2 ∧
      2 * (quantSigma σ0 (15 / 4)) ^ 2 < (quantSigma σ0 6) ^ 2 + (quantSigma σ0 3) ^ 2 := by
    have havg : (1 / 4 : ℝ) * 6 + (1 - 1 / 4 : ℝ) * 3 = (15 / 4 : ℝ) := by norm_num
    have hbar_pos : 0 < (quantSigma σ0 (15 / 4)) ^ 2 := sq_pos_of_pos (quantSigma_pos hσ0)
    have hlo_eq : (quantSigma σ0 3) ^ 2 = (2 : ℝ) ^ (3 / 2 : ℝ) * (quantSigma σ0 (15 / 4)) ^ 2 := by
      rw [quantSigma_sq_ratio σ0 3 (15 / 4)]; norm_num
    have h2lt : (2 : ℝ) < (2 : ℝ) ^ (3 / 2 : ℝ) := by
      calc (2 : ℝ) = (2 : ℝ) ^ (1 : ℝ) := (Real.rpow_one 2).symm
        _ < (2 : ℝ) ^ (3 / 2 : ℝ) :=
          Real.rpow_lt_rpow_of_exponent_lt (by norm_num) (by norm_num)
    have hlo_gt : 2 * (quantSigma σ0 (15 / 4)) ^ 2 < (quantSigma σ0 3) ^ 2 := by
      rw [hlo_eq]; nlinarith
    exact ⟨havg, hlo_gt, by nlinarith [sq_nonneg (quantSigma σ0 6)]⟩
  -- Regime 2: (8, 3, rho=1/5) -> b_bar = 4
  have hc2 : (1 / 5 : ℝ) * 8 + (1 - 1 / 5 : ℝ) * 3 = 4 ∧
      (quantSigma σ0 3) ^ 2 = 4 * (quantSigma σ0 4) ^ 2 ∧
      (quantSigma σ0 8) ^ 2 + (quantSigma σ0 3) ^ 2 = (1025 / 256 : ℝ) * (quantSigma σ0 4) ^ 2 ∧
      2 * (quantSigma σ0 4) ^ 2 < (quantSigma σ0 8) ^ 2 + (quantSigma σ0 3) ^ 2 := by
    have havg : (1 / 5 : ℝ) * 8 + (1 - 1 / 5 : ℝ) * 3 = 4 := by norm_num
    have hlo : (quantSigma σ0 3) ^ 2 = 4 * (quantSigma σ0 4) ^ 2 := by
      rw [quantSigma_sq_ratio σ0 3 4]
      have hpow : (2 : ℝ) ^ (2 * (4 - 3 : ℝ)) = 4 := by
        rw [show (2 * (4 - 3 : ℝ)) = (2 : ℝ) by norm_num, Real.rpow_two]; norm_num
      rw [hpow]
    have hhi : (quantSigma σ0 8) ^ 2 = (1 / 256 : ℝ) * (quantSigma σ0 4) ^ 2 := by
      rw [quantSigma_sq_ratio σ0 8 4]
      have hpow : (2 : ℝ) ^ (2 * (4 - 8 : ℝ)) = (1 / 256 : ℝ) := by
        rw [show (2 * (4 - 8 : ℝ)) = -(8 : ℝ) by norm_num,
            Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 2),
            show (8 : ℝ) = ((8 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
        norm_num
      rw [hpow]
    have hsum : (quantSigma σ0 8) ^ 2 + (quantSigma σ0 3) ^ 2 =
        (1025 / 256 : ℝ) * (quantSigma σ0 4) ^ 2 := by linarith
    have hpos : 0 < (quantSigma σ0 4) ^ 2 := sq_pos_of_pos (quantSigma_pos hσ0)
    exact ⟨havg, hlo, hsum, by linarith⟩
  -- Regime 3: (5, 3, rho=1/4) -> b_bar = 7/2
  have hc3 : (1 / 4 : ℝ) * 5 + (1 - 1 / 4 : ℝ) * 3 = (7 / 2 : ℝ) ∧
      (quantSigma σ0 3) ^ 2 = 2 * (quantSigma σ0 (7 / 2)) ^ 2 ∧
      (quantSigma σ0 5) ^ 2 + (quantSigma σ0 3) ^ 2 = (17 / 8 : ℝ) * (quantSigma σ0 (7 / 2)) ^ 2 ∧
      2 * (quantSigma σ0 (7 / 2)) ^ 2 < (quantSigma σ0 5) ^ 2 + (quantSigma σ0 3) ^ 2 := by
    have havg : (1 / 4 : ℝ) * 5 + (1 - 1 / 4 : ℝ) * 3 = (7 / 2 : ℝ) := by norm_num
    have hlo : (quantSigma σ0 3) ^ 2 = 2 * (quantSigma σ0 (7 / 2)) ^ 2 := by
      rw [quantSigma_sq_ratio σ0 3 (7 / 2)]
      have hpow : (2 : ℝ) ^ (2 * (7 / 2 - 3 : ℝ)) = 2 := by
        rw [show (2 * (7 / 2 - 3 : ℝ)) = (1 : ℝ) by norm_num, Real.rpow_one]
      rw [hpow]
    have hhi : (quantSigma σ0 5) ^ 2 = (1 / 8 : ℝ) * (quantSigma σ0 (7 / 2)) ^ 2 := by
      rw [quantSigma_sq_ratio σ0 5 (7 / 2)]
      have hpow : (2 : ℝ) ^ (2 * (7 / 2 - 5 : ℝ)) = (1 / 8 : ℝ) := by
        rw [show (2 * (7 / 2 - 5 : ℝ)) = -(3 : ℝ) by norm_num,
            Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 2),
            show (3 : ℝ) = ((3 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
        norm_num
      rw [hpow]
    have hsum : (quantSigma σ0 5) ^ 2 + (quantSigma σ0 3) ^ 2 =
        (17 / 8 : ℝ) * (quantSigma σ0 (7 / 2)) ^ 2 := by linarith
    have hpos : 0 < (quantSigma σ0 (7 / 2)) ^ 2 := sq_pos_of_pos (quantSigma_pos hσ0)
    exact ⟨havg, hlo, hsum, by linarith⟩
  -- Regime 4: Sub-half-bit escape (6, 15/4, rho=1/10) -> b_bar = 159/40
  have hc4 : (1 / 10 : ℝ) * 6 + (1 - 1 / 10 : ℝ) * (15 / 4 : ℝ) = (159 / 40 : ℝ) ∧
      (quantSigma σ0 6) ^ 2 + (quantSigma σ0 (15 / 4)) ^ 2 <
        2 * (quantSigma σ0 (159 / 40)) ^ 2 := by
    have havg : (1 / 10 : ℝ) * 6 + (1 - 1 / 10 : ℝ) * (15 / 4 : ℝ) = (159 / 40 : ℝ) := by norm_num
    have hhi_eq : (quantSigma σ0 6) ^ 2 =
        (2 : ℝ) ^ (-(81 / 20 : ℝ)) * (quantSigma σ0 (159 / 40)) ^ 2 := by
      rw [quantSigma_sq_ratio σ0 6 (159 / 40)]; norm_num
    have hlo_eq : (quantSigma σ0 (15 / 4)) ^ 2 =
        (2 : ℝ) ^ (9 / 20 : ℝ) * (quantSigma σ0 (159 / 40)) ^ 2 := by
      rw [quantSigma_sq_ratio σ0 (15 / 4) (159 / 40)]; norm_num
    have hhi_le : (2 : ℝ) ^ (-(81 / 20 : ℝ)) ≤ (1 / 16 : ℝ) := by
      have h1 : (2 : ℝ) ^ (-(81 / 20 : ℝ)) ≤ (2 : ℝ) ^ (-(4 : ℝ)) :=
        Real.rpow_le_rpow_of_exponent_le (by norm_num) (by norm_num)
      have h2 : (2 : ℝ) ^ (-(4 : ℝ)) = (1 / 16 : ℝ) := by
        rw [Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 2),
            show (4 : ℝ) = ((4 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
        norm_num
      linarith
    have hlo_lt : (2 : ℝ) ^ (9 / 20 : ℝ) < (3 / 2 : ℝ) := by
      have h1 : (2 : ℝ) ^ (9 / 20 : ℝ) ≤ (2 : ℝ) ^ (1 / 2 : ℝ) :=
        Real.rpow_le_rpow_of_exponent_le (by norm_num) (by norm_num)
      have hsq : ((2 : ℝ) ^ (1 / 2 : ℝ)) ^ 2 = 2 := by
        rw [two_rpow_sq, show (2 * (1 / 2 : ℝ)) = (1 : ℝ) by norm_num, Real.rpow_one]
      have hpos : 0 < (2 : ℝ) ^ (1 / 2 : ℝ) := Real.rpow_pos_of_pos (by norm_num) (1 / 2)
      nlinarith
    have hbar_pos : 0 < (quantSigma σ0 (159 / 40)) ^ 2 :=
      sq_pos_of_pos (quantSigma_pos hσ0)
    exact ⟨havg, by rw [hhi_eq, hlo_eq]; nlinarith⟩
  exact ⟨hc1, hc2, hc3, hc4⟩

theorem thm_4b_linear_kl_escape_threshold
    (σ0 b_lo b_hi ρ b_bar : ℝ)
    (hσ0 : 0 < σ0) (hb : b_lo < b_hi)
    (hρ0 : 0 < ρ) (hρ1 : ρ < 1)
    (hb_bar : b_bar = ρ * b_hi + (1 - ρ) * b_lo) :
    0 < rKLThreshold b_lo b_bar b_hi ∧
    rKLThreshold b_lo b_bar b_hi < 1 ∧
    ρ < rKLThreshold b_lo b_bar b_hi ∧
    rKLThreshold b_lo b_bar b_hi <
      rMGFThreshold (quantSigma σ0 b_lo) (quantSigma σ0 b_bar) (quantSigma σ0 b_hi) ∧
    rMGFThreshold (quantSigma σ0 b_lo) (quantSigma σ0 b_bar) (quantSigma σ0 b_hi) < 1 ∧
    (∀ r : ℝ,
      r * (quantSigma σ0 b_hi) ^ 2 + (1 - r) * (quantSigma σ0 b_lo) ^ 2 <
        (quantSigma σ0 b_bar) ^ 2 ↔
      rKLThreshold b_lo b_bar b_hi < r) ∧
    (∀ r : ℝ,
      r * Real.exp ((quantSigma σ0 b_hi) ^ 2 / 2) +
        (1 - r) * Real.exp ((quantSigma σ0 b_lo) ^ 2 / 2) <
        Real.exp ((quantSigma σ0 b_bar) ^ 2 / 2) ↔
      rMGFThreshold (quantSigma σ0 b_lo) (quantSigma σ0 b_bar) (quantSigma σ0 b_hi) < r) := by
  have hb_lo_lt_bar : b_lo < b_bar := by nlinarith
  have hb_bar_lt_hi : b_bar < b_hi := by nlinarith
  have h4_hi_bar : (4 : ℝ) ^ (-b_hi) < (4 : ℝ) ^ (-b_bar) :=
    Real.rpow_lt_rpow_of_exponent_lt (by norm_num) (by linarith)
  have h4_bar_lo : (4 : ℝ) ^ (-b_bar) < (4 : ℝ) ^ (-b_lo) :=
    Real.rpow_lt_rpow_of_exponent_lt (by norm_num) (by linarith)
  have hden4_pos : 0 < (4 : ℝ) ^ (-b_lo) - (4 : ℝ) ^ (-b_hi) := by linarith
  have hrkl_pos : 0 < rKLThreshold b_lo b_bar b_hi := by
    unfold rKLThreshold; exact div_pos (by linarith) hden4_pos
  have hrkl_lt1 : rKLThreshold b_lo b_bar b_hi < 1 := by
    unfold rKLThreshold; rw [div_lt_one hden4_pos]; linarith
  -- ρ < rKL^* by strict convexity of 4^{-b} = exp(-b ln 4)
  have hρ_lt_rkl : ρ < rKLThreshold b_lo b_bar b_hi := by
    unfold rKLThreshold
    rw [lt_div_iff₀ hden4_pos]
    have hlog4_pos : 0 < Real.log 4 := Real.log_pos (by norm_num)
    have hcv := exp_strict_convex_comb
      (show -b_hi * Real.log 4 < -b_lo * Real.log 4 by nlinarith) hρ0 hρ1
    have hr1 : (4 : ℝ) ^ (-b_bar) = Real.exp (ρ * (-b_hi * Real.log 4) + (1 - ρ) * (-b_lo * Real.log 4)) := by
      rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 4), hb_bar]; congr 1; ring
    have hr2 : (4 : ℝ) ^ (-b_hi) = Real.exp (-b_hi * Real.log 4) := by
      rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 4)]; congr 1; ring
    have hr3 : (4 : ℝ) ^ (-b_lo) = Real.exp (-b_lo * Real.log 4) := by
      rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 4)]; congr 1; ring
    rw [← hr1, ← hr2, ← hr3] at hcv
    linarith [show ρ * ((4 : ℝ) ^ (-b_lo) - (4 : ℝ) ^ (-b_hi)) =
      (4 : ℝ) ^ (-b_lo) - (ρ * (4 : ℝ) ^ (-b_hi) + (1 - ρ) * (4 : ℝ) ^ (-b_lo)) by ring]
  -- Variance ordering σ_hi² < σ_bar² < σ_lo²
  have hσ0_sq : 0 < σ0 ^ 2 := sq_pos_of_pos hσ0
  have hv_hi_bar : (quantSigma σ0 b_hi) ^ 2 < (quantSigma σ0 b_bar) ^ 2 := by
    rw [quantSigma_sq, quantSigma_sq]; exact mul_lt_mul_of_pos_left h4_hi_bar hσ0_sq
  have hv_bar_lo : (quantSigma σ0 b_bar) ^ 2 < (quantSigma σ0 b_lo) ^ 2 := by
    rw [quantSigma_sq, quantSigma_sq]; exact mul_lt_mul_of_pos_left h4_bar_lo hσ0_sq
  have he_hi_bar : Real.exp ((quantSigma σ0 b_hi) ^ 2 / 2) <
      Real.exp ((quantSigma σ0 b_bar) ^ 2 / 2) :=
    Real.exp_lt_exp.mpr (by linarith)
  have he_bar_lo : Real.exp ((quantSigma σ0 b_bar) ^ 2 / 2) <
      Real.exp ((quantSigma σ0 b_lo) ^ 2 / 2) :=
    Real.exp_lt_exp.mpr (by linarith)
  have hden_mgf_pos : 0 < Real.exp ((quantSigma σ0 b_lo) ^ 2 / 2) -
      Real.exp ((quantSigma σ0 b_hi) ^ 2 / 2) := by linarith
  -- rKL^* < rMGF^* by strict convexity of exp(· / 2)
  have hrkl_lt_rmgf : rKLThreshold b_lo b_bar b_hi <
      rMGFThreshold (quantSigma σ0 b_lo) (quantSigma σ0 b_bar) (quantSigma σ0 b_hi) := by
    set t := rKLThreshold b_lo b_bar b_hi
    have hbar_comb : (quantSigma σ0 b_bar) ^ 2 / 2 =
        t * ((quantSigma σ0 b_hi) ^ 2 / 2) + (1 - t) * ((quantSigma σ0 b_lo) ^ 2 / 2) := by
      dsimp only [t, rKLThreshold]
      rw [quantSigma_sq, quantSigma_sq, quantSigma_sq]
      have hd : (4 : ℝ) ^ (-b_lo) - (4 : ℝ) ^ (-b_hi) ≠ 0 := ne_of_gt hden4_pos
      field_simp [hd]; ring
    have hcv := exp_strict_convex_comb
      (show (quantSigma σ0 b_hi) ^ 2 / 2 < (quantSigma σ0 b_lo) ^ 2 / 2 by linarith)
      hrkl_pos hrkl_lt1
    rw [← hbar_comb] at hcv
    unfold rMGFThreshold
    rw [lt_div_iff₀ hden_mgf_pos]
    linarith
  have hrmgf_lt1 : rMGFThreshold (quantSigma σ0 b_lo) (quantSigma σ0 b_bar)
      (quantSigma σ0 b_hi) < 1 := by
    unfold rMGFThreshold; rw [div_lt_one hden_mgf_pos]; linarith
  -- Exact iff for linear / second-order KL
  have hiff_kl : ∀ r : ℝ,
      r * (quantSigma σ0 b_hi) ^ 2 + (1 - r) * (quantSigma σ0 b_lo) ^ 2 <
        (quantSigma σ0 b_bar) ^ 2 ↔
      rKLThreshold b_lo b_bar b_hi < r := by
    intro r
    unfold rKLThreshold
    rw [quantSigma_sq, quantSigma_sq, quantSigma_sq, div_lt_iff₀ hden4_pos]
    constructor
    · intro h
      have hmul : σ0 ^ 2 * ((4 : ℝ) ^ (-b_lo) - (4 : ℝ) ^ (-b_bar)) <
          σ0 ^ 2 * (r * ((4 : ℝ) ^ (-b_lo) - (4 : ℝ) ^ (-b_hi))) := by linarith
      nlinarith
    · intro h
      have hmul := mul_lt_mul_of_pos_left h hσ0_sq
      linarith
  -- Exact iff for Gaussian Jensen-MGF
  have hiff_mgf : ∀ r : ℝ,
      r * Real.exp ((quantSigma σ0 b_hi) ^ 2 / 2) +
        (1 - r) * Real.exp ((quantSigma σ0 b_lo) ^ 2 / 2) <
        Real.exp ((quantSigma σ0 b_bar) ^ 2 / 2) ↔
      rMGFThreshold (quantSigma σ0 b_lo) (quantSigma σ0 b_bar) (quantSigma σ0 b_hi) < r := by
    intro r
    unfold rMGFThreshold
    rw [div_lt_iff₀ hden_mgf_pos]
    constructor <;> intro h <;> linarith
  exact ⟨hrkl_pos, hrkl_lt1, hρ_lt_rkl, hrkl_lt_rmgf, hrmgf_lt1, hiff_kl, hiff_mgf⟩

/-! ### Group 2: Cluster 4A-det — Softmax `1/Z + ψ(δ)` Identity & `χ²` Box-Duality -/

theorem thm_4a_softmax_tilt_bridge {L : ℕ} (hL : 0 < L) (z_hat δ : Fin L → ℝ) :
    isPosProbDist (softmaxVec z_hat) ∧
    (∀ i : Fin L, softmaxVec (fun j => z_hat j + δ j) i = tiltedProb (softmaxVec z_hat) δ i) := by
  have hne : (Finset.univ : Finset (Fin L)).Nonempty := ⟨⟨0, hL⟩, Finset.mem_univ _⟩
  have hZ0_pos : 0 < ∑ j : Fin L, Real.exp (z_hat j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) hne
  have hZ1_pos : 0 < ∑ j : Fin L, Real.exp (z_hat j + δ j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos _) hne
  refine ⟨⟨fun i => div_pos (Real.exp_pos _) hZ0_pos, ?_⟩, ?_⟩
  · unfold softmaxVec
    rw [← sum_div_eq, div_self (ne_of_gt hZ0_pos)]
  · intro i
    unfold softmaxVec tiltedProb tiltZ
    have hnum : Real.exp (z_hat i) / (∑ j : Fin L, Real.exp (z_hat j)) * Real.exp (δ i) =
        Real.exp (z_hat i + δ i) / (∑ j : Fin L, Real.exp (z_hat j)) := by
      rw [Real.exp_add]; ring
    have hden : ∑ j : Fin L, Real.exp (z_hat j) / (∑ k : Fin L, Real.exp (z_hat k)) * Real.exp (δ j) =
        (∑ j : Fin L, Real.exp (z_hat j + δ j)) / (∑ k : Fin L, Real.exp (z_hat k)) := by
      rw [sum_div_eq]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Real.exp_add]; ring
    rw [hnum, hden]
    have h0ne : (∑ j : Fin L, Real.exp (z_hat j)) ≠ 0 := ne_of_gt hZ0_pos
    have h1ne : (∑ j : Fin L, Real.exp (z_hat j + δ j)) ≠ 0 := ne_of_gt hZ1_pos
    field_simp [h0ne, h1ne]

theorem thm_4a_softmax_psi_identity_and_jensen {L D : ℕ}
    (a_hat δ : Fin L → ℝ) (Vc : Fin L → Fin D → ℝ)
    (ha : isProbDist a_hat)
    (hcenter : ∀ d : Fin D, weightedVecSum a_hat Vc d = 0) :
    (∀ x : ℝ, 0 ≤ softmaxPsi x) ∧
    0 < tiltZ a_hat δ ∧
    Real.exp (∑ i : Fin L, a_hat i * δ i) ≤ tiltZ a_hat δ ∧
    isProbDist (tiltedProb a_hat δ) ∧
    (∀ d : Fin D,
      ∑ i : Fin L, (tiltedProb a_hat δ i - a_hat i) * Vc i d =
        (1 / tiltZ a_hat δ) * (∑ i : Fin L, a_hat i * δ i * Vc i d) +
        (1 / tiltZ a_hat δ) * (∑ i : Fin L, a_hat i * softmaxPsi (δ i) * Vc i d)) := by
  have hpsi_nn : ∀ x : ℝ, 0 ≤ softmaxPsi x := fun x => by
    unfold softmaxPsi; linarith [Real.add_one_le_exp x]
  -- Jensen: Z ≥ exp(∑ a_hat i * δ i)
  have hjensen : Real.exp (∑ i : Fin L, a_hat i * δ i) ≤ tiltZ a_hat δ := by
    set μ := ∑ i : Fin L, a_hat i * δ i
    have hpt : ∀ i : Fin L, a_hat i * (1 + (δ i - μ)) ≤ a_hat i * Real.exp (δ i - μ) := fun i =>
      mul_le_mul_of_nonneg_left (by linarith [Real.add_one_le_exp (δ i - μ)]) (ha.1 i)
    have hsum := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hpt i
    have hlhs : ∑ i : Fin L, a_hat i * (1 + (δ i - μ)) = 1 := by
      have hrw : ∀ i : Fin L, a_hat i * (1 + (δ i - μ)) =
          a_hat i + a_hat i * δ i - a_hat i * μ := fun i => by ring
      simp_rw [hrw, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ha.2]
      dsimp only [μ]; ring
    have hmul := mul_le_mul_of_nonneg_left hsum (le_of_lt (Real.exp_pos μ))
    rw [hlhs, mul_one, Finset.mul_sum] at hmul
    have hrhs : ∑ i : Fin L, Real.exp μ * (a_hat i * Real.exp (δ i - μ)) = tiltZ a_hat δ := by
      unfold tiltZ
      refine Finset.sum_congr rfl fun i _ => ?_
      have he : Real.exp μ * Real.exp (δ i - μ) = Real.exp (δ i) := by
        rw [← Real.exp_add]; ring_nf
      calc Real.exp μ * (a_hat i * Real.exp (δ i - μ))
          = a_hat i * (Real.exp μ * Real.exp (δ i - μ)) := by ring
        _ = a_hat i * Real.exp (δ i) := by rw [he]
    linarith
  have hZ_pos : 0 < tiltZ a_hat δ := lt_of_lt_of_le (Real.exp_pos _) hjensen
  have hprob : isProbDist (tiltedProb a_hat δ) := by
    refine ⟨fun i => div_nonneg (mul_nonneg (ha.1 i) (le_of_lt (Real.exp_pos _))) (le_of_lt hZ_pos), ?_⟩
    unfold tiltedProb
    rw [← sum_div_eq]
    exact div_self (ne_of_gt hZ_pos)
  have hid : ∀ d : Fin D,
      ∑ i : Fin L, (tiltedProb a_hat δ i - a_hat i) * Vc i d =
        (1 / tiltZ a_hat δ) * (∑ i : Fin L, a_hat i * δ i * Vc i d) +
        (1 / tiltZ a_hat δ) * (∑ i : Fin L, a_hat i * softmaxPsi (δ i) * Vc i d) := by
    intro d
    have hcd : ∑ i : Fin L, a_hat i * Vc i d = 0 := hcenter d
    have hpt : ∀ i : Fin L, (tiltedProb a_hat δ i - a_hat i) * Vc i d =
        (1 / tiltZ a_hat δ) * (a_hat i * Vc i d) +
        (1 / tiltZ a_hat δ) * (a_hat i * δ i * Vc i d) +
        (1 / tiltZ a_hat δ) * (a_hat i * softmaxPsi (δ i) * Vc i d) -
        a_hat i * Vc i d := by
      intro i
      unfold tiltedProb softmaxPsi
      have hZne : tiltZ a_hat δ ≠ 0 := ne_of_gt hZ_pos
      field_simp [hZne]; ring
    simp_rw [hpt, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, hcd]
    ring
  exact ⟨hpsi_nn, hZ_pos, hjensen, hprob, hid⟩

theorem thm_4a_output_decomp_and_spectral_chi2 {L D : ℕ}
    (a_hat δ : Fin L → ℝ) (V V_hat : Fin L → Fin D → ℝ)
    (ha : isPosProbDist a_hat)
    (σ_max : ℝ) (hσ_nn : 0 ≤ σ_max)
    (hspec : ∀ u : Fin D → ℝ,
      ∑ i : Fin L, a_hat i *
        (vecInner (fun d => V_hat i d - weightedVecSum a_hat V_hat d) u) ^ 2 ≤
        σ_max ^ 2 * vecSqNorm u) :
    (∀ d : Fin D,
      weightedVecSum a_hat V_hat d - weightedVecSum (tiltedProb a_hat δ) V d =
        (∑ i : Fin L, (a_hat i - tiltedProb a_hat δ i) *
          (V_hat i d - weightedVecSum a_hat V_hat d)) +
        (∑ i : Fin L, tiltedProb a_hat δ i * (V_hat i d - V i d))) ∧
    chi2Div (tiltedProb a_hat δ) a_hat =
      (∑ i : Fin L, a_hat i * (Real.exp (δ i)) ^ 2) / (tiltZ a_hat δ) ^ 2 - 1 ∧
    0 ≤ chi2Div (tiltedProb a_hat δ) a_hat ∧
    vecSqNorm (fun d =>
      ∑ i : Fin L, (a_hat i - tiltedProb a_hat δ i) *
        (V_hat i d - weightedVecSum a_hat V_hat d)) ≤
      σ_max ^ 2 * chi2Div (tiltedProb a_hat δ) a_hat ∧
    Real.sqrt (vecSqNorm (fun d =>
      ∑ i : Fin L, (a_hat i - tiltedProb a_hat δ i) *
        (V_hat i d - weightedVecSum a_hat V_hat d))) ≤
      σ_max * Real.sqrt (chi2Div (tiltedProb a_hat δ) a_hat) := by
  have ha_prob : isProbDist a_hat := ⟨fun i => le_of_lt (ha.1 i), ha.2⟩
  have hcore := thm_4a_softmax_psi_identity_and_jensen (D := 0) a_hat δ (fun _ => Fin.elim0) ha_prob
    (fun d => Fin.elim0 d)
  have hZ_pos : 0 < tiltZ a_hat δ := hcore.2.1
  have ha_tilt_prob : isProbDist (tiltedProb a_hat δ) := hcore.2.2.2.1
  -- Part 1: exact attention-output decomposition
  have hdecomp : ∀ d : Fin D,
      weightedVecSum a_hat V_hat d - weightedVecSum (tiltedProb a_hat δ) V d =
        (∑ i : Fin L, (a_hat i - tiltedProb a_hat δ i) *
          (V_hat i d - weightedVecSum a_hat V_hat d)) +
        (∑ i : Fin L, tiltedProb a_hat δ i * (V_hat i d - V i d)) := by
    intro d
    set o_hat := weightedVecSum a_hat V_hat d
    have hrw : ∀ i : Fin L, (a_hat i - tiltedProb a_hat δ i) * (V_hat i d - o_hat) +
        tiltedProb a_hat δ i * (V_hat i d - V i d) =
        a_hat i * V_hat i d - tiltedProb a_hat δ i * V i d -
        (a_hat i - tiltedProb a_hat δ i) * o_hat := fun i => by ring
    rw [← Finset.sum_add_distrib]
    simp_rw [hrw, Finset.sum_sub_distrib, ← Finset.sum_mul, Finset.sum_sub_distrib,
      ha.2, ha_tilt_prob.2]
    dsimp only [o_hat]; unfold weightedVecSum; ring
  -- Part 2: exact χ² tilted representation
  have hchi2_eq : chi2Div (tiltedProb a_hat δ) a_hat =
      (∑ i : Fin L, a_hat i * (Real.exp (δ i)) ^ 2) / (tiltZ a_hat δ) ^ 2 - 1 := by
    unfold chi2Div
    have hpt : ∀ i : Fin L, (tiltedProb a_hat δ i - a_hat i) ^ 2 / a_hat i =
        (a_hat i * (Real.exp (δ i)) ^ 2) / (tiltZ a_hat δ) ^ 2 -
        2 * tiltedProb a_hat δ i + a_hat i := by
      intro i
      unfold tiltedProb
      have hai : a_hat i ≠ 0 := ne_of_gt (ha.1 i)
      have hZne : tiltZ a_hat δ ≠ 0 := ne_of_gt hZ_pos
      field_simp [hai, hZne]; ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← sum_div_eq,
      ← Finset.mul_sum, ha_tilt_prob.2, ha.2]
    ring
  -- Part 3: nonnegativity of χ²
  have hchi2_nn : 0 ≤ chi2Div (tiltedProb a_hat δ) a_hat :=
    Finset.sum_nonneg fun i _ => div_nonneg (sq_nonneg _) (le_of_lt (ha.1 i))
  -- Part 4: weighted spectral-χ² Cauchy-Schwarz bound
  have hbound : vecSqNorm (fun d =>
      ∑ i : Fin L, (a_hat i - tiltedProb a_hat δ i) *
        (V_hat i d - weightedVecSum a_hat V_hat d)) ≤
      σ_max ^ 2 * chi2Div (tiltedProb a_hat δ) a_hat := by
    set Vc : Fin L → Fin D → ℝ := fun i d => V_hat i d - weightedVecSum a_hat V_hat d
    set w : Fin D → ℝ := fun d => ∑ i : Fin L, (a_hat i - tiltedProb a_hat δ i) * Vc i d
    have hw_nn : 0 ≤ vecSqNorm w := Finset.sum_nonneg fun d _ => sq_nonneg _
    have hinner : vecSqNorm w =
        ∑ i : Fin L, (a_hat i - tiltedProb a_hat δ i) * vecInner (Vc i) w := by
      unfold vecSqNorm vecInner
      calc ∑ d : Fin D, (w d) ^ 2
          = ∑ d : Fin D, (∑ i : Fin L, (a_hat i - tiltedProb a_hat δ i) * Vc i d) * w d := by
            refine Finset.sum_congr rfl fun d _ => ?_
            rw [sq]
        _ = ∑ d : Fin D, ∑ i : Fin L, (a_hat i - tiltedProb a_hat δ i) * (Vc i d * w d) := by
            refine Finset.sum_congr rfl fun d _ => ?_
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => by ring
        _ = ∑ i : Fin L, ∑ d : Fin D, (a_hat i - tiltedProb a_hat δ i) * (Vc i d * w d) :=
            Finset.sum_comm
        _ = ∑ i : Fin L, (a_hat i - tiltedProb a_hat δ i) * ∑ d : Fin D, Vc i d * w d := by
            refine Finset.sum_congr rfl fun i _ => by rw [← Finset.mul_sum]
    set f : Fin L → ℝ := fun i => (a_hat i - tiltedProb a_hat δ i) / Real.sqrt (a_hat i)
    set g : Fin L → ℝ := fun i => Real.sqrt (a_hat i) * vecInner (Vc i) w
    have hfg : ∑ i : Fin L, f i * g i = vecSqNorm w := by
      rw [hinner]
      refine Finset.sum_congr rfl fun i _ => ?_
      dsimp only [f, g]
      have hsq : Real.sqrt (a_hat i) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (ha.1 i))
      field_simp [hsq]
    have hf2 : ∑ i : Fin L, (f i) ^ 2 = chi2Div (tiltedProb a_hat δ) a_hat := by
      unfold chi2Div
      refine Finset.sum_congr rfl fun i _ => ?_
      dsimp only [f]
      rw [div_pow, Real.sq_sqrt (le_of_lt (ha.1 i))]
      have hsq_eq : (a_hat i - tiltedProb a_hat δ i) ^ 2 = (tiltedProb a_hat δ i - a_hat i) ^ 2 := by
        ring
      rw [hsq_eq]
    have hg2 : ∑ i : Fin L, (g i) ^ 2 = ∑ i : Fin L, a_hat i * (vecInner (Vc i) w) ^ 2 := by
      refine Finset.sum_congr rfl fun i _ => ?_
      dsimp only [g]
      rw [mul_pow, Real.sq_sqrt (le_of_lt (ha.1 i))]
    have hcs := fin_cauchy_schwarz f g
    rw [hfg, hf2, hg2] at hcs
    have hsp := hspec w
    have hsq_le : (vecSqNorm w) ^ 2 ≤ chi2Div (tiltedProb a_hat δ) a_hat * (σ_max ^ 2 * vecSqNorm w) :=
      hcs.trans (mul_le_mul_of_nonneg_left hsp hchi2_nn)
    rcases eq_or_lt_of_le hw_nn with hw0 | hw_pos
    · rw [← hw0]; exact mul_nonneg (sq_nonneg _) hchi2_nn
    · have hsq_le' : vecSqNorm w * vecSqNorm w ≤
          (σ_max ^ 2 * chi2Div (tiltedProb a_hat δ) a_hat) * vecSqNorm w := by
        calc vecSqNorm w * vecSqNorm w = (vecSqNorm w) ^ 2 := (sq _).symm
          _ ≤ chi2Div (tiltedProb a_hat δ) a_hat * (σ_max ^ 2 * vecSqNorm w) := hsq_le
          _ = (σ_max ^ 2 * chi2Div (tiltedProb a_hat δ) a_hat) * vecSqNorm w := by ring
      exact le_of_mul_le_mul_right hsq_le' hw_pos
  have hbound_sqrt : Real.sqrt (vecSqNorm (fun d =>
      ∑ i : Fin L, (a_hat i - tiltedProb a_hat δ i) *
        (V_hat i d - weightedVecSum a_hat V_hat d))) ≤
      σ_max * Real.sqrt (chi2Div (tiltedProb a_hat δ) a_hat) := by
    calc Real.sqrt (vecSqNorm (fun d =>
            ∑ i : Fin L, (a_hat i - tiltedProb a_hat δ i) *
              (V_hat i d - weightedVecSum a_hat V_hat d)))
        ≤ Real.sqrt (σ_max ^ 2 * chi2Div (tiltedProb a_hat δ) a_hat) :=
          Real.sqrt_le_sqrt hbound
      _ = Real.sqrt (σ_max ^ 2) * Real.sqrt (chi2Div (tiltedProb a_hat δ) a_hat) :=
          Real.sqrt_mul (sq_nonneg σ_max) _
      _ = σ_max * Real.sqrt (chi2Div (tiltedProb a_hat δ) a_hat) := by
          rw [Real.sqrt_sq hσ_nn]
  exact ⟨hdecomp, hchi2_eq, hchi2_nn, hbound, hbound_sqrt⟩

theorem thm_4a_chi2_box_duality {L : ℕ}
    (a_hat δ η : Fin L → ℝ) (lam : ℝ)
    (ha : isPosProbDist a_hat)
    (hδ : ∀ i : Fin L, |δ i| ≤ η i)
    (hlam : 0 < lam)
    (hPhi : boxDualPhi a_hat η lam < 0) :
    chi2Div (tiltedProb a_hat δ) a_hat ≤ lam ^ 2 / (-boxDualPhi a_hat η lam) - 1 := by
  have _ := hlam
  have hdecomp := thm_4a_output_decomp_and_spectral_chi2 (D := 0) a_hat δ
    (fun _ => Fin.elim0) (fun _ => Fin.elim0) ha 0 (le_refl 0) (by intro u; simp [vecInner, vecSqNorm])
  have hchi2_eq := hdecomp.2.1
  have hZ_pos : 0 < tiltZ a_hat δ :=
    (thm_4a_softmax_psi_identity_and_jensen (D := 0) a_hat δ (fun _ => Fin.elim0)
      ⟨fun i => le_of_lt (ha.1 i), ha.2⟩ (fun d => Fin.elim0 d)).2.1
  -- Convex quadratic endpoint lemma: for l ≤ u ≤ r, u² - 2λu ≤ max(l² - 2λl, r² - 2λr)
  have hquad : ∀ l u r : ℝ, l ≤ u → u ≤ r →
      u ^ 2 - 2 * lam * u ≤ max (l ^ 2 - 2 * lam * l) (r ^ 2 - 2 * lam * r) := by
    intro l u r hlu hur
    rcases eq_or_lt_of_le (hlu.trans hur) with hlr_eq | hlr_lt
    · have hu_eq : u = l := by linarith
      rw [hu_eq]; exact le_max_left _ _
    · set M := max (l ^ 2 - 2 * lam * l) (r ^ 2 - 2 * lam * r)
      have hMl : l ^ 2 - 2 * lam * l ≤ M := le_max_left _ _
      have hMr : r ^ 2 - 2 * lam * r ≤ M := le_max_right _ _
      have hid : (r - l) * (u ^ 2 - 2 * lam * u) =
          (r - u) * (l ^ 2 - 2 * lam * l) + (u - l) * (r ^ 2 - 2 * lam * r) -
          (r - l) * (r - u) * (u - l) := by ring
      have hcomb : (r - u) * (l ^ 2 - 2 * lam * l) + (u - l) * (r ^ 2 - 2 * lam * r) ≤
          (r - l) * M := by
        have h1 : (r - u) * (l ^ 2 - 2 * lam * l) ≤ (r - u) * M :=
          mul_le_mul_of_nonneg_left hMl (by linarith)
        have h2 : (u - l) * (r ^ 2 - 2 * lam * r) ≤ (u - l) * M :=
          mul_le_mul_of_nonneg_left hMr (by linarith)
        linarith
      have hprod_nn : 0 ≤ (r - l) * (r - u) * (u - l) :=
        mul_nonneg (mul_nonneg (by linarith) (by linarith)) (by linarith)
      nlinarith
  have hsum_le : ∑ i : Fin L, a_hat i * ((Real.exp (δ i)) ^ 2 - 2 * lam * Real.exp (δ i)) ≤
      boxDualPhi a_hat η lam := by
    unfold boxDualPhi
    refine Finset.sum_le_sum fun i _ => ?_
    have hbi := abs_le.mp (hδ i)
    exact mul_le_mul_of_nonneg_left
      (hquad (Real.exp (-η i)) (Real.exp (δ i)) (Real.exp (η i))
        (Real.exp_le_exp.mpr hbi.1) (Real.exp_le_exp.mpr hbi.2))
      (le_of_lt (ha.1 i))
  have hsq_bound : ∑ i : Fin L, a_hat i * (Real.exp (δ i)) ^ 2 ≤
      2 * lam * tiltZ a_hat δ + boxDualPhi a_hat η lam := by
    have hsplit : ∑ i : Fin L, a_hat i * ((Real.exp (δ i)) ^ 2 - 2 * lam * Real.exp (δ i)) =
        (∑ i : Fin L, a_hat i * (Real.exp (δ i)) ^ 2) - 2 * lam * tiltZ a_hat δ := by
      unfold tiltZ
      have hrw : ∀ i : Fin L, a_hat i * ((Real.exp (δ i)) ^ 2 - 2 * lam * Real.exp (δ i)) =
          a_hat i * (Real.exp (δ i)) ^ 2 - 2 * lam * (a_hat i * Real.exp (δ i)) := fun i => by ring
      simp_rw [hrw, Finset.sum_sub_distrib, ← Finset.mul_sum]
    linarith
  set P := -boxDualPhi a_hat η lam
  have hP_pos : 0 < P := by dsimp only [P]; linarith
  have hZ := tiltZ a_hat δ
  have hstep1 : (∑ i : Fin L, a_hat i * (Real.exp (δ i)) ^ 2) / (tiltZ a_hat δ) ^ 2 ≤
      (2 * lam * tiltZ a_hat δ - P) / (tiltZ a_hat δ) ^ 2 := by
    apply div_le_div_of_nonneg_right _ (sq_nonneg _)
    dsimp only [P]; linarith
  have hstep2 : (2 * lam * tiltZ a_hat δ - P) / (tiltZ a_hat δ) ^ 2 ≤ lam ^ 2 / P := by
    rw [div_le_div_iff₀ (sq_pos_of_pos hZ_pos) hP_pos]
    nlinarith [sq_nonneg (lam * tiltZ a_hat δ - P)]
  rw [hchi2_eq]
  linarith

theorem thm_4a_chi2_uniform_kantorovich {L : ℕ}
    (a_hat δ : Fin L → ℝ) (η0 : ℝ)
    (ha : isPosProbDist a_hat)
    (hδ : ∀ i : Fin L, |δ i| ≤ η0) :
    boxDualPhi a_hat (fun _ => η0) (Real.cosh η0) = -1 ∧
    chi2Div (tiltedProb a_hat δ) a_hat ≤ (Real.sinh η0) ^ 2 ∧
    (∃ (a2 δ2 : Fin 2 → ℝ),
      isPosProbDist a2 ∧
      (∀ i : Fin 2, |δ2 i| ≤ η0) ∧
      chi2Div (tiltedProb a2 δ2) a2 = (Real.sinh η0) ^ 2) := by
  have hη0_nn : 0 ≤ η0 := by
    by_cases hL : L = 0
    · subst hL; have h0 := ha.2; simp at h0
    · exact (abs_nonneg (δ ⟨0, Nat.pos_of_ne_zero hL⟩)).trans (hδ ⟨0, Nat.pos_of_ne_zero hL⟩)
  have he_mul : Real.exp η0 * Real.exp (-η0) = 1 := by rw [← Real.exp_add]; simp
  have hPhi_eq : boxDualPhi a_hat (fun _ => η0) (Real.cosh η0) = -1 := by
    unfold boxDualPhi
    have hl : (Real.exp (-η0)) ^ 2 - 2 * Real.cosh η0 * Real.exp (-η0) = -1 := by
      rw [Real.cosh_eq]
      calc (Real.exp (-η0)) ^ 2 - 2 * ((Real.exp η0 + Real.exp (-η0)) / 2) * Real.exp (-η0)
          = -(Real.exp η0 * Real.exp (-η0)) := by ring
        _ = -1 := by rw [he_mul]
    have hr : (Real.exp η0) ^ 2 - 2 * Real.cosh η0 * Real.exp η0 = -1 := by
      rw [Real.cosh_eq]
      calc (Real.exp η0) ^ 2 - 2 * ((Real.exp η0 + Real.exp (-η0)) / 2) * Real.exp η0
          = -(Real.exp η0 * Real.exp (-η0)) := by ring
        _ = -1 := by rw [he_mul]
    simp_rw [hl, hr, max_self, mul_neg, mul_one, Finset.sum_neg_distrib, ha.2]
  have hbound : chi2Div (tiltedProb a_hat δ) a_hat ≤ (Real.sinh η0) ^ 2 := by
    have hbox := thm_4a_chi2_box_duality a_hat δ (fun _ => η0) (Real.cosh η0) ha hδ
      (Real.cosh_pos η0) (by rw [hPhi_eq]; norm_num)
    rw [hPhi_eq] at hbox
    have hcs := Real.cosh_sq_sub_sinh_sq η0
    linarith [show (Real.cosh η0) ^ 2 / -(-1 : ℝ) - 1 = (Real.cosh η0) ^ 2 - 1 by ring]
  -- Exact 2-point attainment witness
  have hwit : ∃ (a2 δ2 : Fin 2 → ℝ),
      isPosProbDist a2 ∧
      (∀ i : Fin 2, |δ2 i| ≤ η0) ∧
      chi2Div (tiltedProb a2 δ2) a2 = (Real.sinh η0) ^ 2 := by
    set S := Real.exp η0 + Real.exp (-η0)
    have hS_pos : 0 < S := add_pos (Real.exp_pos _) (Real.exp_pos _)
    set a2 : Fin 2 → ℝ := fun i => if i = 0 then Real.exp (-η0) / S else Real.exp η0 / S
    set δ2 : Fin 2 → ℝ := fun i => if i = 0 then η0 else -η0
    refine ⟨a2, δ2, ?_, ?_, ?_⟩
    · refine ⟨fun i => ?_, ?_⟩
      · fin_cases i <;> simp [a2, Real.exp_pos, hS_pos]
      · rw [Fin.sum_univ_two]; simp [a2]; field_simp [ne_of_gt hS_pos]; dsimp only [S]; ring
    · intro i
      fin_cases i
      · simp [δ2, abs_of_nonneg hη0_nn]
      · simp [δ2, abs_neg, abs_of_nonneg hη0_nn]
    · have ha2 : isPosProbDist a2 := by
        refine ⟨fun i => ?_, ?_⟩
        · fin_cases i <;> simp [a2, Real.exp_pos, hS_pos]
        · rw [Fin.sum_univ_two]; simp [a2]; field_simp [ne_of_gt hS_pos]; dsimp only [S]; ring
      have hchi2 := (thm_4a_output_decomp_and_spectral_chi2 (D := 0) a2 δ2
        (fun _ => Fin.elim0) (fun _ => Fin.elim0) ha2 0 (le_refl 0)
        (by intro u; simp [vecInner, vecSqNorm])).2.1
      rw [hchi2]
      have hZ2 : tiltZ a2 δ2 = 2 / S := by
        unfold tiltZ
        rw [Fin.sum_univ_two]; simp [a2, δ2]
        have h1 : Real.exp (-η0) / S * Real.exp η0 = (Real.exp η0 * Real.exp (-η0)) / S := by ring
        have h2 : Real.exp η0 / S * Real.exp (-η0) = (Real.exp η0 * Real.exp (-η0)) / S := by ring
        rw [h1, h2, he_mul]; ring
      have hnum : ∑ i : Fin 2, a2 i * (Real.exp (δ2 i)) ^ 2 = 1 := by
        rw [Fin.sum_univ_two]; simp [a2, δ2]
        have h1 : Real.exp (-η0) / S * (Real.exp η0) ^ 2 =
            ((Real.exp η0 * Real.exp (-η0)) * Real.exp η0) / S := by ring
        have h2 : Real.exp η0 / S * (Real.exp (-η0)) ^ 2 =
            ((Real.exp η0 * Real.exp (-η0)) * Real.exp (-η0)) / S := by ring
        rw [h1, h2, he_mul]
        have hSne : S ≠ 0 := ne_of_gt hS_pos
        field_simp [hSne]; rfl
      rw [hnum, hZ2]
      have hcosh : Real.cosh η0 = S / 2 := Real.cosh_eq η0
      have hcs := Real.cosh_sq_sub_sinh_sq η0
      have hSne : S ≠ 0 := ne_of_gt hS_pos
      have halg : 1 / (2 / S) ^ 2 - 1 = (S / 2) ^ 2 - 1 := by field_simp [hSne]
      rw [halg, ← hcosh]; linarith
  exact ⟨hPhi_eq, hbound, hwit⟩

/-! ### Group 3: Cluster 4C-2 — Causal-Markov Hybrid Memory Converse & Query-First Counterexample -/

theorem thm_4c2_causal_zero_error_converse (m b B_kv B_rec : ℕ)
    (enc : (Fin m → Fin (2 ^ b)) → Fin (2 ^ B_kv) × Fin (2 ^ B_rec))
    (dec : Fin (2 ^ B_kv) × Fin (2 ^ B_rec) → Fin m → Fin (2 ^ b))
    (hzero : ∀ (X : Fin m → Fin (2 ^ b)) (i : Fin m), dec (enc X) i = X i) :
    m * b ≤ B_kv + B_rec := by
  have hinj : Function.Injective enc := by
    intro X₁ X₂ heq
    funext i
    rw [← hzero X₁ i, ← hzero X₂ i, heq]
  have hcard := Fintype.card_le_of_injective enc hinj
  rw [Fintype.card_fun, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin,
      Fintype.card_fin, Fintype.card_fin, ← pow_mul, ← pow_add] at hcard
  have hmul_comm : b * m = m * b := Nat.mul_comm b m
  rw [hmul_comm] at hcard
  exact (Nat.pow_le_pow_iff_right (by norm_num : 1 < 2)).mp hcard

theorem thm_4c2_causal_fano_converse (m b B_kv B_rec : ℕ)
    (hm : 0 < m) (hb : 0 < b)
    (enc : (Fin m → Fin (2 ^ b)) → Fin (2 ^ B_kv) × Fin (2 ^ B_rec))
    (dec : Fin (2 ^ B_kv) × Fin (2 ^ B_rec) → Fin m → Fin (2 ^ b)) :
    0 ≤ avgQueryError enc dec ∧
    avgQueryError enc dec ≤ 1 ∧
    (m : ℝ) * ((b : ℝ) -
      avgQueryError enc dec * (Real.log ((2 ^ b - 1 : ℕ) : ℝ) / Real.log 2) -
      binaryEntropyBits (avgQueryError enc dec)) ≤ (B_kv + B_rec : ℝ) ∧
    (m : ℝ) * ((b : ℝ) * (1 - avgQueryError enc dec) -
      binaryEntropyBits (avgQueryError enc dec)) ≤ (B_kv + B_rec : ℝ) := by
  let Ω := Fin m → Fin (2 ^ b)
  let S := Fin (2 ^ B_kv) × Fin (2 ^ B_rec)
  have hcardΩ : Fintype.card Ω = (2 ^ b) ^ m := by
    simp [Ω, Fintype.card_fin]
  have hcardS : Fintype.card S = 2 ^ (B_kv + B_rec) := by
    simp [S, Fintype.card_prod, Fintype.card_fin, pow_add]
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hΩ_pos : (0 : ℝ) < ((2 ^ b : ℕ) : ℝ) ^ m := by positivity
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have h2b_ge2 : 2 ≤ 2 ^ b := by
    calc 2 = 2 ^ 1 := by norm_num
      _ ≤ 2 ^ b := Nat.pow_le_pow_right (by norm_num) hb
  -- Basic bounds on Pe = avgQueryError enc dec
  have hPe0 : 0 ≤ avgQueryError enc dec := by
    unfold avgQueryError
    apply div_nonneg _ (mul_nonneg (le_of_lt hm_pos) (le_of_lt hΩ_pos))
    exact Finset.sum_nonneg fun X _ => Finset.sum_nonneg fun i _ => by split_ifs <;> norm_num
  have hPe1 : avgQueryError enc dec ≤ 1 := by
    unfold avgQueryError
    rw [div_le_one (mul_pos hm_pos hΩ_pos)]
    calc ∑ X : Ω, ∑ i : Fin m, (if dec (enc X) i ≠ X i then (1 : ℝ) else 0)
        ≤ ∑ _X : Ω, ∑ _i : Fin m, (1 : ℝ) :=
          Finset.sum_le_sum fun X _ => Finset.sum_le_sum fun i _ => by split_ifs <;> norm_num
      _ = (m : ℝ) * ((2 ^ b : ℕ) : ℝ) ^ m := by
          simp [hcardΩ, Nat.cast_pow]; ring
  -- Fiber decomposition by state s : S
  let F : S → Finset Ω := fun s => Finset.univ.filter (fun X : Ω => enc X = s)
  let N : S → ℕ := fun s => (F s).card
  let w : S → ℝ := fun s => (N s : ℝ) / (((2 ^ b : ℕ) : ℝ) ^ m)
  have hN_sum : ∑ s : S, N s = (2 ^ b) ^ m := by
    have h1 := Finset.card_eq_sum_card_fiberwise (f := enc) (s := (Finset.univ : Finset Ω))
      (t := (Finset.univ : Finset S)) (fun _ _ => Finset.mem_univ _)
    have hcard_univ : (Finset.univ : Finset Ω).card = (2 ^ b) ^ m := by
      simpa using hcardΩ
    rw [hcard_univ] at h1
    exact h1.symm
  have hw_nn : ∀ s : S, 0 ≤ w s := fun s => div_nonneg (Nat.cast_nonneg _) (le_of_lt hΩ_pos)
  have hw_sum : ∑ s : S, w s = 1 := by
    dsimp only [w]
    rw [← sum_div_eq, ← Nat.cast_sum, hN_sum, Nat.cast_pow]
    exact div_self (ne_of_gt hΩ_pos)
  -- Step 1: H(S) ≤ (B_kv + B_rec) * ln 2
  have hS_ne : (Finset.univ : Finset S).Nonempty := by
    refine ⟨(⟨0, by positivity⟩, ⟨0, by positivity⟩), Finset.mem_univ _⟩
  have hHS_ub : shannonEntropyNat w ≤ ((B_kv + B_rec : ℕ) : ℝ) * Real.log 2 := by
    unfold shannonEntropyNat
    have h1 := neg_sum_mul_log_le_log_card (Finset.univ : Finset S) w hS_ne
      (fun s _ => hw_nn s) hw_sum
    have hcard_eq : ((Finset.univ : Finset S).card : ℝ) = (2 : ℝ) ^ (B_kv + B_rec) := by
      have : (Finset.univ : Finset S).card = 2 ^ (B_kv + B_rec) := by simpa using hcardS
      rw [this]; push_cast; rfl
    rw [hcard_eq, Real.log_pow] at h1
    exact h1
  -- Step 2: H(S) = m * b * ln 2 - ∑ s, w s * ln (N s)
  have hHS_eq : shannonEntropyNat w =
      (m : ℝ) * (b : ℝ) * Real.log 2 - ∑ s : S, w s * Real.log (N s : ℝ) := by
    unfold shannonEntropyNat
    have hlogΩ : Real.log (((2 ^ b : ℕ) : ℝ) ^ m) = (m : ℝ) * (b : ℝ) * Real.log 2 := by
      rw [Real.log_pow, Nat.cast_pow, Nat.cast_ofNat, Real.log_pow]; ring
    have hpt : ∀ s : S, w s * Real.log (w s) =
        w s * Real.log (N s : ℝ) - w s * ((m : ℝ) * (b : ℝ) * Real.log 2) := by
      intro s
      by_cases hNs : N s = 0
      · have hws0 : w s = 0 := by dsimp only [w]; rw [hNs]; simp
        rw [hws0]; simp
      · have hNs_pos : (0 : ℝ) < (N s : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hNs)
        dsimp only [w]
        rw [Real.log_div (ne_of_gt hNs_pos) (ne_of_gt hΩ_pos), hlogΩ]; ring
    simp_rw [hpt, Finset.sum_sub_distrib, ← Finset.sum_mul, hw_sum]
    ring
  -- Step 3: Per-fiber subadditivity + single-coordinate Fano
  let marg : S → Fin m → Fin (2 ^ b) → ℝ := fun s i x =>
    (((F s).filter (fun X => X i = x)).card : ℝ) / (N s : ℝ)
  let errF : S → Fin m → ℝ := fun s i =>
    if N s = 0 then 0 else 1 - marg s i (dec s i)
  have herrF_bounds : ∀ s i, 0 ≤ errF s i ∧ errF s i ≤ 1 := by
    intro s i
    dsimp only [errF]
    split_ifs with hNs
    · exact ⟨le_refl 0, by norm_num⟩
    · have hNs_pos : (0 : ℝ) < (N s : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hNs)
      have hcard_le : ((F s).filter (fun X => X i = dec s i)).card ≤ N s :=
        Finset.card_filter_le _ _
      have hm0 : 0 ≤ marg s i (dec s i) :=
        div_nonneg (Nat.cast_nonneg _) (le_of_lt hNs_pos)
      have hm1 : marg s i (dec s i) ≤ 1 := by
        dsimp only [marg]
        exact (div_le_one hNs_pos).mpr (Nat.cast_le.mpr hcard_le)
      exact ⟨by linarith, by linarith⟩
  have hfiber_fano : ∀ s : S, N s ≠ 0 →
      Real.log (N s : ℝ) ≤
        ∑ i : Fin m, (binaryEntropyNat (errF s i) +
          errF s i * Real.log ((2 ^ b - 1 : ℕ) : ℝ)) := by
    intro s hNs
    have hNs_pos : (0 : ℝ) < (N s : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hNs)
    -- Subadditivity on F s: log (N s) ≤ ∑ i, H(marg s i)
    have hmarg_sum : ∀ i : Fin m, ∑ x : Fin (2 ^ b), marg s i x = 1 := by
      intro i
      dsimp only [marg]
      rw [← sum_div_eq, ← Nat.cast_sum]
      have h1 := Finset.card_eq_sum_card_fiberwise (f := fun X : Ω => X i) (s := F s)
        (t := (Finset.univ : Finset (Fin (2 ^ b)))) (fun _ _ => Finset.mem_univ _)
      rw [← h1]
      exact div_self (ne_of_gt hNs_pos)
    have hsubadd : Real.log (N s : ℝ) ≤ ∑ i : Fin m, shannonEntropyNat (marg s i) := by
      have hq_pos : ∀ X ∈ F s, 0 < ∏ i : Fin m, marg s i (X i) := by
        intro X hX
        refine Finset.prod_pos fun i _ => div_pos ?_ hNs_pos
        exact Nat.cast_pos.mpr (Finset.card_pos.mpr ⟨X, Finset.mem_filter.mpr ⟨hX, rfl⟩⟩)
      have hq_sum : ∑ X ∈ F s, ∏ i : Fin m, marg s i (X i) ≤ 1 := by
        calc ∑ X ∈ F s, ∏ i : Fin m, marg s i (X i)
            ≤ ∑ X : Ω, ∏ i : Fin m, marg s i (X i) :=
              Finset.sum_le_univ_sum_of_nonneg fun X =>
                Finset.prod_nonneg fun i _ => div_nonneg (Nat.cast_nonneg _) (le_of_lt hNs_pos)
          _ = ∏ i : Fin m, ∑ x : Fin (2 ^ b), marg s i x := (Fintype.prod_sum (marg s)).symm
          _ = 1 := by simp [hmarg_sum]
      have hg := gibbs_ineq_finset (F s) (fun _ => 1 / (N s : ℝ))
        (fun X => ∏ i : Fin m, marg s i (X i))
        (fun _ _ => div_nonneg zero_le_one (le_of_lt hNs_pos))
        (by rw [Finset.sum_const, nsmul_eq_mul]; change (N s : ℝ) * (1 / (N s : ℝ)) = 1; field_simp [ne_of_gt hNs_pos])
        hq_pos hq_sum
      have hrhs : ∑ _X ∈ F s, (1 / (N s : ℝ)) * Real.log (1 / (N s : ℝ)) = -Real.log (N s : ℝ) := by
        rw [Finset.sum_const, nsmul_eq_mul, one_div, Real.log_inv]
        change (N s : ℝ) * ((N s : ℝ)⁻¹ * -Real.log (N s : ℝ)) = -Real.log (N s : ℝ)
        field_simp [ne_of_gt hNs_pos]
      have hlhs : ∑ X ∈ F s, (1 / (N s : ℝ)) * Real.log (∏ i : Fin m, marg s i (X i)) =
          -∑ i : Fin m, shannonEntropyNat (marg s i) := by
        have hlogp : ∀ X ∈ F s,
            (1 / (N s : ℝ)) * Real.log (∏ i : Fin m, marg s i (X i)) =
            ∑ i : Fin m, (1 / (N s : ℝ)) * Real.log (marg s i (X i)) := by
          intro X hX
          have hne_i : ∀ i ∈ (Finset.univ : Finset (Fin m)), marg s i (X i) ≠ 0 := fun i _ =>
            ne_of_gt (div_pos (Nat.cast_pos.mpr (Finset.card_pos.mpr
              ⟨X, Finset.mem_filter.mpr ⟨hX, rfl⟩⟩)) hNs_pos)
          rw [Real.log_prod (f := fun i : Fin m => marg s i (X i)) hne_i, Finset.mul_sum]
        rw [Finset.sum_congr rfl hlogp, Finset.sum_comm]
        unfold shannonEntropyNat
        rw [Finset.sum_neg_distrib, neg_neg]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [← Finset.sum_fiberwise (F s) (fun X : Ω => X i)
          (fun X => (1 / (N s : ℝ)) * Real.log (marg s i (X i)))]
        refine Finset.sum_congr rfl fun x _ => ?_
        have hconst : ∑ X ∈ (F s).filter (fun X : Ω => X i = x),
            (1 / (N s : ℝ)) * Real.log (marg s i (X i)) =
            ∑ _X ∈ (F s).filter (fun X : Ω => X i = x),
            (1 / (N s : ℝ)) * Real.log (marg s i x) :=
          Finset.sum_congr rfl fun X hX => by rw [(Finset.mem_filter.mp hX).2]
        rw [hconst, Finset.sum_const, nsmul_eq_mul]
        dsimp only [marg]; ring
      linarith
    -- Single-coordinate Fano for each i : Fin m
    have hcoord : ∀ i : Fin m, shannonEntropyNat (marg s i) ≤
        binaryEntropyNat (errF s i) + errF s i * Real.log ((2 ^ b - 1 : ℕ) : ℝ) := by
      intro i
      set xhat := dec s i
      set p := marg s i
      have hp_nn : ∀ x, 0 ≤ p x := fun x => div_nonneg (Nat.cast_nonneg _) (le_of_lt hNs_pos)
      have hp_sum : ∑ x : Fin (2 ^ b), p x = 1 := hmarg_sum i
      set rest := (Finset.univ : Finset (Fin (2 ^ b))).erase xhat
      have hrest_card : rest.card = 2 ^ b - 1 := by
        rw [Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Fintype.card_fin]
      have hrest_ne : rest.Nonempty := Finset.card_pos.mp (by omega)
      have hsum_split : ∑ x : Fin (2 ^ b), p x = p xhat + ∑ x ∈ rest, p x := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ xhat)]
      have hrest_sum : ∑ x ∈ rest, p x = errF s i := by
        dsimp only [errF]; rw [ite_eq_right_iff.mpr (fun h => (hNs h).elim)]; linarith
      have hent_split : shannonEntropyNat p =
          -(p xhat * Real.log (p xhat)) + (-(∑ x ∈ rest, p x * Real.log (p x))) := by
        unfold shannonEntropyNat
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ xhat)]; ring
      have hsc := scaled_entropy_le rest p hrest_ne (fun x _ => hp_nn x)
      rw [hrest_sum, hrest_card] at hsc
      have h1e : 1 - errF s i = p xhat := by
        dsimp only [errF]; rw [ite_eq_right_iff.mpr (fun h => (hNs h).elim)]; ring
      unfold binaryEntropyNat
      rw [hent_split, h1e]
      linarith
    exact hsubadd.trans (Finset.sum_le_sum fun i _ => hcoord i)
  -- Step 4: Average over (s, i) ∈ S × Fin m
  have herr_avg : (∑ s : S, ∑ i : Fin m, (w s / (m : ℝ)) * errF s i) = avgQueryError enc dec := by
    unfold avgQueryError
    have hpt : ∀ s : S, ∑ i : Fin m, (w s / (m : ℝ)) * errF s i =
        (∑ X ∈ F s, ∑ i : Fin m, if dec (enc X) i ≠ X i then (1 : ℝ) else 0) /
          ((m : ℝ) * ((2 ^ b : ℕ) : ℝ) ^ m) := by
      intro s
      by_cases hNs : N s = 0
      · have hF0 : F s = ∅ := Finset.card_eq_zero.mp hNs
        have hws0 : w s = 0 := by dsimp only [w]; rw [hNs]; simp
        simp [hF0, hws0]
      · have hNs_pos : (0 : ℝ) < (N s : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hNs)
        rw [Finset.sum_comm, sum_div_eq]
        refine Finset.sum_congr rfl fun i _ => ?_
        have hcnt : (∑ X ∈ F s, if dec (enc X) i ≠ X i then (1 : ℝ) else 0) =
            (N s : ℝ) - (((F s).filter (fun X => X i = dec s i)).card : ℝ) := by
          have h1 : ∑ X ∈ F s, (if dec (enc X) i ≠ X i then (1 : ℝ) else 0) =
              ∑ X ∈ F s, (1 - if X i = dec s i then (1 : ℝ) else 0) := by
            refine Finset.sum_congr rfl fun X hX => ?_
            have hXs : enc X = s := (Finset.mem_filter.mp hX).2
            rw [hXs]
            by_cases h : X i = dec s i
            · simp [h]
            · have hne : dec s i ≠ X i := Ne.symm h
              simp [h, hne]
          rw [h1, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, mul_one,
              ← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_one]
        rw [hcnt]
        dsimp only [w, errF, marg]
        rw [ite_eq_right_iff.mpr (fun h => (hNs h).elim)]
        have hm_ne : (m : ℝ) ≠ 0 := ne_of_gt hm_pos
        have hΩ_ne : ((2 ^ b : ℕ) : ℝ) ^ m ≠ 0 := ne_of_gt hΩ_pos
        have hNs_ne : (N s : ℝ) ≠ 0 := ne_of_gt hNs_pos
        field_simp [hm_ne, hΩ_ne, hNs_ne]
    simp_rw [hpt, ← sum_div_eq]
    congr 1
    exact Finset.sum_fiberwise (Finset.univ : Finset Ω) enc
      (fun X => ∑ i : Fin m, if dec (enc X) i ≠ X i then (1 : ℝ) else 0)
  -- Jensen on S × Fin m for binaryEntropyNat
  have hwt_nn : ∀ p : S × Fin m, 0 ≤ w p.1 / (m : ℝ) := fun p =>
    div_nonneg (hw_nn p.1) (le_of_lt hm_pos)
  have hwt_sum : ∑ p : S × Fin m, w p.1 / (m : ℝ) = 1 := by
    rw [Fintype.sum_prod_type]
    simp_rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hm_ne : (m : ℝ) ≠ 0 := ne_of_gt hm_pos
    have hrw : ∀ s : S, (m : ℝ) * (w s / (m : ℝ)) = w s := fun s => by field_simp [hm_ne]
    simp_rw [hrw]
    exact hw_sum
  have hjensen := binaryEntropyNat_jensen (fun p : S × Fin m => w p.1 / (m : ℝ))
    (fun p : S × Fin m => errF p.1 p.2) hwt_nn hwt_sum
    (fun p => (herrF_bounds p.1 p.2).1) (fun p => (herrF_bounds p.1 p.2).2)
  have hj1 : ∑ p : S × Fin m, (w p.1 / (m : ℝ)) * binaryEntropyNat (errF p.1 p.2) =
      ∑ s : S, ∑ i : Fin m, (w s / (m : ℝ)) * binaryEntropyNat (errF s i) :=
    Fintype.sum_prod_type _
  have hj2 : ∑ p : S × Fin m, (w p.1 / (m : ℝ)) * errF p.1 p.2 =
      ∑ s : S, ∑ i : Fin m, (w s / (m : ℝ)) * errF s i :=
    Fintype.sum_prod_type _
  rw [hj1, hj2, herr_avg] at hjensen
  -- Combine Steps 1-4
  have hsum_wlogN : ∑ s : S, w s * Real.log (N s : ℝ) ≤
      (m : ℝ) * (binaryEntropyNat (avgQueryError enc dec) +
        avgQueryError enc dec * Real.log ((2 ^ b - 1 : ℕ) : ℝ)) := by
    have hpt : ∀ s : S, w s * Real.log (N s : ℝ) ≤
        ∑ i : Fin m, w s * (binaryEntropyNat (errF s i) +
          errF s i * Real.log ((2 ^ b - 1 : ℕ) : ℝ)) := by
      intro s
      by_cases hNs : N s = 0
      · have hws0 : w s = 0 := by dsimp only [w]; rw [hNs]; simp
        simp [hws0]
      · rw [← Finset.mul_sum]
        exact mul_le_mul_of_nonneg_left (hfiber_fano s hNs) (hw_nn s)
    have h1 := Finset.sum_le_sum fun s (_ : s ∈ Finset.univ) => hpt s
    have h2 : ∑ s : S, ∑ i : Fin m, w s * (binaryEntropyNat (errF s i) +
        errF s i * Real.log ((2 ^ b - 1 : ℕ) : ℝ)) =
        (m : ℝ) * ((∑ s : S, ∑ i : Fin m, (w s / (m : ℝ)) * binaryEntropyNat (errF s i)) +
          (∑ s : S, ∑ i : Fin m, (w s / (m : ℝ)) * errF s i) *
            Real.log ((2 ^ b - 1 : ℕ) : ℝ)) := by
      have hm_ne : (m : ℝ) ≠ 0 := ne_of_gt hm_pos
      rw [mul_add, Finset.mul_sum, Finset.sum_mul, Finset.mul_sum]
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun s _ => ?_
      rw [Finset.mul_sum, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      field_simp [hm_ne]
    rw [h2, herr_avg] at h1
    have h3 : (m : ℝ) * ((∑ s : S, ∑ i : Fin m, (w s / (m : ℝ)) * binaryEntropyNat (errF s i)) +
        avgQueryError enc dec * Real.log ((2 ^ b - 1 : ℕ) : ℝ)) ≤
        (m : ℝ) * (binaryEntropyNat (avgQueryError enc dec) +
          avgQueryError enc dec * Real.log ((2 ^ b - 1 : ℕ) : ℝ)) :=
      mul_le_mul_of_nonneg_left (by linarith) (le_of_lt hm_pos)
    exact h1.trans h3
  have hsharp : (m : ℝ) * ((b : ℝ) -
      avgQueryError enc dec * (Real.log ((2 ^ b - 1 : ℕ) : ℝ) / Real.log 2) -
      binaryEntropyBits (avgQueryError enc dec)) ≤ (B_kv + B_rec : ℝ) := by
    have hnat : (m : ℝ) * (b : ℝ) * Real.log 2 -
        (m : ℝ) * (binaryEntropyNat (avgQueryError enc dec) +
          avgQueryError enc dec * Real.log ((2 ^ b - 1 : ℕ) : ℝ)) ≤
        (B_kv + B_rec : ℝ) * Real.log 2 := by
      have hcast : ((B_kv + B_rec : ℕ) : ℝ) = (B_kv + B_rec : ℝ) := by push_cast; rfl
      rw [hcast] at hHS_ub
      linarith
    have hdiv := (div_le_iff₀ hlog2_pos).mpr hnat
    unfold binaryEntropyBits
    have hlhs : ((m : ℝ) * (b : ℝ) * Real.log 2 -
        (m : ℝ) * (binaryEntropyNat (avgQueryError enc dec) +
          avgQueryError enc dec * Real.log ((2 ^ b - 1 : ℕ) : ℝ))) / Real.log 2 =
        (m : ℝ) * ((b : ℝ) -
          avgQueryError enc dec * (Real.log ((2 ^ b - 1 : ℕ) : ℝ) / Real.log 2) -
          binaryEntropyNat (avgQueryError enc dec) / Real.log 2) := by
      have hl2 : Real.log 2 ≠ 0 := ne_of_gt hlog2_pos
      field_simp [hl2]; ring
    linarith
  have hweak : (m : ℝ) * ((b : ℝ) * (1 - avgQueryError enc dec) -
      binaryEntropyBits (avgQueryError enc dec)) ≤ (B_kv + B_rec : ℝ) := by
    have h2b_sub_pos : (0 : ℝ) < ((2 ^ b - 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
    have hlog_le : Real.log ((2 ^ b - 1 : ℕ) : ℝ) / Real.log 2 ≤ (b : ℝ) := by
      rw [div_le_iff₀ hlog2_pos]
      have hle : ((2 ^ b - 1 : ℕ) : ℝ) ≤ (2 : ℝ) ^ b := by
        have : (2 ^ b - 1 : ℕ) ≤ 2 ^ b := Nat.sub_le _ _
        exact_mod_cast this
      calc Real.log ((2 ^ b - 1 : ℕ) : ℝ)
          ≤ Real.log ((2 : ℝ) ^ b) := Real.log_le_log h2b_sub_pos hle
        _ = (b : ℝ) * Real.log 2 := Real.log_pow 2 b
    have hstep : (m : ℝ) * ((b : ℝ) * (1 - avgQueryError enc dec) -
        binaryEntropyBits (avgQueryError enc dec)) ≤
        (m : ℝ) * ((b : ℝ) -
          avgQueryError enc dec * (Real.log ((2 ^ b - 1 : ℕ) : ℝ) / Real.log 2) -
          binaryEntropyBits (avgQueryError enc dec)) := by
      apply mul_le_mul_of_nonneg_left _ (le_of_lt hm_pos)
      nlinarith
    exact hstep.trans hsharp
  exact ⟨hPe0, hPe1, hsharp, hweak⟩

theorem thm_4c2_causal_fano_randomized_converse {R : ℕ} (m b B_kv B_rec : ℕ)
    (hm : 0 < m) (hb : 0 < b)
    (p : Fin R → ℝ) (hp : isProbDist p)
    (enc : Fin R → (Fin m → Fin (2 ^ b)) → Fin (2 ^ B_kv) × Fin (2 ^ B_rec))
    (dec : Fin R → Fin (2 ^ B_kv) × Fin (2 ^ B_rec) → Fin m → Fin (2 ^ b)) :
    (m : ℝ) * ((b : ℝ) -
      (∑ r : Fin R, p r * avgQueryError (enc r) (dec r)) *
        (Real.log ((2 ^ b - 1 : ℕ) : ℝ) / Real.log 2) -
      binaryEntropyBits (∑ r : Fin R, p r * avgQueryError (enc r) (dec r))) ≤
      (B_kv + B_rec : ℝ) ∧
    (m : ℝ) * ((b : ℝ) * (1 - ∑ r : Fin R, p r * avgQueryError (enc r) (dec r)) -
      binaryEntropyBits (∑ r : Fin R, p r * avgQueryError (enc r) (dec r))) ≤
      (B_kv + B_rec : ℝ) := by
  have hdet : ∀ r : Fin R,
      0 ≤ avgQueryError (enc r) (dec r) ∧
      avgQueryError (enc r) (dec r) ≤ 1 ∧
      (m : ℝ) * ((b : ℝ) -
        avgQueryError (enc r) (dec r) * (Real.log ((2 ^ b - 1 : ℕ) : ℝ) / Real.log 2) -
        binaryEntropyBits (avgQueryError (enc r) (dec r))) ≤ (B_kv + B_rec : ℝ) ∧
      (m : ℝ) * ((b : ℝ) * (1 - avgQueryError (enc r) (dec r)) -
        binaryEntropyBits (avgQueryError (enc r) (dec r))) ≤ (B_kv + B_rec : ℝ) :=
    fun r => thm_4c2_causal_fano_converse m b B_kv B_rec hm hb (enc r) (dec r)
  have hm_nn : (0 : ℝ) ≤ (m : ℝ) := Nat.cast_nonneg m
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hjensen_nat := binaryEntropyNat_jensen p (fun r => avgQueryError (enc r) (dec r))
    hp.1 hp.2 (fun r => (hdet r).1) (fun r => (hdet r).2.1)
  have hjensen_bits : ∑ r : Fin R, p r * binaryEntropyBits (avgQueryError (enc r) (dec r)) ≤
      binaryEntropyBits (∑ r : Fin R, p r * avgQueryError (enc r) (dec r)) := by
    unfold binaryEntropyBits
    have hrw : ∑ r : Fin R, p r * (binaryEntropyNat (avgQueryError (enc r) (dec r)) / Real.log 2) =
        (∑ r : Fin R, p r * binaryEntropyNat (avgQueryError (enc r) (dec r))) / Real.log 2 := by
      rw [sum_div_eq]; refine Finset.sum_congr rfl fun r _ => by ring
    rw [hrw]
    exact div_le_div_of_nonneg_right hjensen_nat (le_of_lt hlog2_pos)
  set c := Real.log ((2 ^ b - 1 : ℕ) : ℝ) / Real.log 2
  set Pe_mix := ∑ r : Fin R, p r * avgQueryError (enc r) (dec r)
  have h1 : (m : ℝ) * ((b : ℝ) - Pe_mix * c - binaryEntropyBits Pe_mix) ≤ (B_kv + B_rec : ℝ) := by
    have hsum_le : ∑ r : Fin R, p r *
        ((m : ℝ) * ((b : ℝ) - avgQueryError (enc r) (dec r) * c -
          binaryEntropyBits (avgQueryError (enc r) (dec r)))) ≤ (B_kv + B_rec : ℝ) := by
      calc ∑ r : Fin R, p r *
              ((m : ℝ) * ((b : ℝ) - avgQueryError (enc r) (dec r) * c -
                binaryEntropyBits (avgQueryError (enc r) (dec r))))
          ≤ ∑ r : Fin R, p r * (B_kv + B_rec : ℝ) :=
            Finset.sum_le_sum fun r _ => mul_le_mul_of_nonneg_left (hdet r).2.2.1 (hp.1 r)
        _ = (B_kv + B_rec : ℝ) := by rw [← Finset.sum_mul, hp.2, one_mul]
    have hsum_eq : ∑ r : Fin R, p r *
        ((m : ℝ) * ((b : ℝ) - avgQueryError (enc r) (dec r) * c -
          binaryEntropyBits (avgQueryError (enc r) (dec r)))) =
        (m : ℝ) * ((b : ℝ) - Pe_mix * c -
          ∑ r : Fin R, p r * binaryEntropyBits (avgQueryError (enc r) (dec r))) := by
      have hpt : ∀ r : Fin R, p r * ((m : ℝ) * ((b : ℝ) - avgQueryError (enc r) (dec r) * c -
          binaryEntropyBits (avgQueryError (enc r) (dec r)))) =
          p r * ((m : ℝ) * (b : ℝ)) - (p r * avgQueryError (enc r) (dec r)) * ((m : ℝ) * c) -
          (p r * binaryEntropyBits (avgQueryError (enc r) (dec r))) * (m : ℝ) := fun r => by ring
      simp_rw [hpt, Finset.sum_sub_distrib, ← Finset.sum_mul, hp.2]
      dsimp only [Pe_mix]; ring
    nlinarith
  have h2 : (m : ℝ) * ((b : ℝ) * (1 - Pe_mix) - binaryEntropyBits Pe_mix) ≤ (B_kv + B_rec : ℝ) := by
    have hsum_le : ∑ r : Fin R, p r *
        ((m : ℝ) * ((b : ℝ) * (1 - avgQueryError (enc r) (dec r)) -
          binaryEntropyBits (avgQueryError (enc r) (dec r)))) ≤ (B_kv + B_rec : ℝ) := by
      calc ∑ r : Fin R, p r *
              ((m : ℝ) * ((b : ℝ) * (1 - avgQueryError (enc r) (dec r)) -
                binaryEntropyBits (avgQueryError (enc r) (dec r))))
          ≤ ∑ r : Fin R, p r * (B_kv + B_rec : ℝ) :=
            Finset.sum_le_sum fun r _ => mul_le_mul_of_nonneg_left (hdet r).2.2.2 (hp.1 r)
        _ = (B_kv + B_rec : ℝ) := by rw [← Finset.sum_mul, hp.2, one_mul]
    have hsum_eq : ∑ r : Fin R, p r *
        ((m : ℝ) * ((b : ℝ) * (1 - avgQueryError (enc r) (dec r)) -
          binaryEntropyBits (avgQueryError (enc r) (dec r)))) =
        (m : ℝ) * ((b : ℝ) * (1 - Pe_mix) -
          ∑ r : Fin R, p r * binaryEntropyBits (avgQueryError (enc r) (dec r))) := by
      have hpt : ∀ r : Fin R, p r * ((m : ℝ) * ((b : ℝ) * (1 - avgQueryError (enc r) (dec r)) -
          binaryEntropyBits (avgQueryError (enc r) (dec r)))) =
          p r * ((m : ℝ) * (b : ℝ)) - (p r * avgQueryError (enc r) (dec r)) * ((m : ℝ) * (b : ℝ)) -
          (p r * binaryEntropyBits (avgQueryError (enc r) (dec r))) * (m : ℝ) := fun r => by ring
      simp_rw [hpt, Finset.sum_sub_distrib, ← Finset.sum_mul, hp.2]
      dsimp only [Pe_mix]; ring
    nlinarith
  exact ⟨h1, h2⟩

private lemma queryFirstStreamAux_eq {m b : ℕ} (q : Fin m) (X : Fin m → Fin (2 ^ b)) :
    ∀ (t : ℕ) (ht : t ≤ m), q.val < t → queryFirstStreamAux q X t ht = X q := by
  intro t
  induction t with
  | zero => intro _ hlt; omega
  | succ t ih =>
    intro ht hlt
    simp only [queryFirstStreamAux]
    by_cases heq : (⟨t, ht⟩ : Fin m) = q
    · rw [ite_eq_left_iff.mpr (fun h => (h heq).elim), heq]
    · rw [ite_eq_right_iff.mpr (fun h => (heq h).elim)]
      have hne : t ≠ q.val := fun h => heq (Fin.ext h)
      exact ih (Nat.le_of_succ_le ht) (by omega)

theorem thm_4c2_query_first_counterexample (m b : ℕ) (hm : 1 ≤ m) :
    (∀ (q : Fin m) (X : Fin m → Fin (2 ^ b)),
      queryFirstDec (queryFirstEnc q X) = X q) ∧
    queryFirstAvgError m b = 0 ∧
    Fintype.card (Fin (2 ^ 0)) = 2 ^ 0 ∧
    Fintype.card (Fin (2 ^ b)) = 2 ^ b ∧
    (2 ≤ m → 1 ≤ b → 0 + b < m * b) := by
  have hpoint : ∀ (q : Fin m) (X : Fin m → Fin (2 ^ b)),
      queryFirstDec (queryFirstEnc q X) = X q :=
    fun q X => queryFirstStreamAux_eq q X m (le_refl m) q.isLt
  have havg : queryFirstAvgError m b = 0 := by
    unfold queryFirstAvgError
    have hden_pos : (0 : ℝ) < (m : ℝ) * ((2 ^ b : ℕ) : ℝ) ^ m := by
      have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (by omega)
      positivity
    have hnum0 : ∑ X : Fin m → Fin (2 ^ b), ∑ q : Fin m,
        (if queryFirstDec (queryFirstEnc q X) ≠ X q then (1 : ℝ) else 0) = 0 :=
      Finset.sum_eq_zero fun X _ => Finset.sum_eq_zero fun q _ => by simp [hpoint q X]
    rw [hnum0, zero_div]
  refine ⟨hpoint, havg, Fintype.card_fin _, Fintype.card_fin _, ?_⟩
  intro hm2 hb1
  have h1 : 1 * b < m * b := Nat.mul_lt_mul_of_pos_right (by omega) (by omega)
  omega

/-! ### Group 4: Cluster 5A-alg — Ward-RAHT Exact 0-Pre-Echo Support & Ky Fan KL Wall -/

theorem thm_5a_lance_williams_ward_monotone {D : ℕ}
    (wA wB wC : ℝ) (μA μB μC : Fin D → ℝ)
    (hwA : 0 < wA) (hwB : 0 < wB) (hwC : 0 < wC) :
    wardDelta (wA + wB) (mergedMean wA μA wB μB) wC μC =
      ((wA + wC) / (wA + wB + wC)) * wardDelta wA μA wC μC +
      ((wB + wC) / (wA + wB + wC)) * wardDelta wB μB wC μC -
      (wC / (wA + wB + wC)) * wardDelta wA μA wB μB ∧
    (wardDelta wA μA wB μB ≤ wardDelta wA μA wC μC →
     wardDelta wA μA wB μB ≤ wardDelta wB μB wC μC →
     wardDelta wA μA wB μB ≤ wardDelta (wA + wB) (mergedMean wA μA wB μB) wC μC) := by
  have hAB : wA + wB ≠ 0 := ne_of_gt (by linarith)
  have hAC : wA + wC ≠ 0 := ne_of_gt (by linarith)
  have hBC : wB + wC ≠ 0 := ne_of_gt (by linarith)
  have hABC : wA + wB + wC ≠ 0 := ne_of_gt (by linarith)
  have hid : wardDelta (wA + wB) (mergedMean wA μA wB μB) wC μC =
      ((wA + wC) / (wA + wB + wC)) * wardDelta wA μA wC μC +
      ((wB + wC) / (wA + wB + wC)) * wardDelta wB μB wC μC -
      (wC / (wA + wB + wC)) * wardDelta wA μA wB μB := by
    unfold wardDelta mergedMean
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
        Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
        ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun d _ => ?_
    field_simp [hAB, hAC, hBC, hABC]; ring
  have hmono : wardDelta wA μA wB μB ≤ wardDelta wA μA wC μC →
      wardDelta wA μA wB μB ≤ wardDelta wB μB wC μC →
      wardDelta wA μA wB μB ≤ wardDelta (wA + wB) (mergedMean wA μA wB μB) wC μC := by
    intro h1 h2
    rw [hid]
    have hc1 : 0 ≤ (wA + wC) / (wA + wB + wC) := div_nonneg (by linarith) (by linarith)
    have hc2 : 0 ≤ (wB + wC) / (wA + wB + wC) := div_nonneg (by linarith) (by linarith)
    have hm1 := mul_le_mul_of_nonneg_left h1 hc1
    have hm2 := mul_le_mul_of_nonneg_left h2 hc2
    have hrew : wardDelta wA μA wB μB =
        ((wA + wC) / (wA + wB + wC)) * wardDelta wA μA wB μB +
        ((wB + wC) / (wA + wB + wC)) * wardDelta wA μA wB μB -
        (wC / (wA + wB + wC)) * wardDelta wA μA wB μB := by field_simp [hABC]; ring
    linarith
  exact ⟨hid, hmono⟩

private lemma wardDelta_symm {D : ℕ} (wA : ℝ) (μA : Fin D → ℝ) (wB : ℝ) (μB : Fin D → ℝ) :
    wardDelta wA μA wB μB = wardDelta wB μB wA μA := by
  unfold wardDelta
  have hsq : ∀ d : Fin D, (μA d - μB d) ^ 2 = (μB d - μA d) ^ 2 := fun d => by ring
  simp_rw [hsq]
  have hc : wA * wB / (wA + wB) = wB * wA / (wB + wA) := by ring
  rw [hc]

private lemma ward_greedy_step_le {D k₁ k₂ k₃ : ℕ}
    (C₁ : Fin k₁ → WardCluster D) (C₂ : Fin k₂ → WardCluster D) (C₃ : Fin k₃ → WardCluster D)
    (Δ₁ Δ₂ : ℝ)
    (h12 : WardGreedyTransition C₁ C₂ Δ₁) (h23 : WardGreedyTransition C₂ C₃ Δ₂) :
    Δ₁ ≤ Δ₂ := by
  rcases h12 with ⟨p, q, m_idx, embed, hmin1, hinj, hmerged, hkeep⟩
  rcases h23 with ⟨r₁, r₂, _, _, hmin2, _, _, _⟩
  rw [← hmin2.2.1]
  by_cases h1 : r₁ = m_idx
  · have h2 : r₂ ≠ m_idx := by intro heq; exact hmin2.1 (h1.trans heq.symm)
    obtain ⟨hup, huq, hC2r2⟩ := hkeep ⟨r₂, h2⟩
    rw [h1, hmerged, hC2r2]
    have hle1 : Δ₁ ≤ clusterDelta (C₁ p) (C₁ (embed ⟨r₂, h2⟩)) :=
      hmin1.2.2 p (embed ⟨r₂, h2⟩) (Ne.symm hup)
    have hle2 : Δ₁ ≤ clusterDelta (C₁ q) (C₁ (embed ⟨r₂, h2⟩)) :=
      hmin1.2.2 q (embed ⟨r₂, h2⟩) (Ne.symm huq)
    rw [← hmin1.2.1] at hle1 hle2 ⊢
    exact (thm_5a_lance_williams_ward_monotone (C₁ p).weight (C₁ q).weight
      (C₁ (embed ⟨r₂, h2⟩)).weight (C₁ p).mean (C₁ q).mean (C₁ (embed ⟨r₂, h2⟩)).mean
      (C₁ p).weight_pos (C₁ q).weight_pos (C₁ (embed ⟨r₂, h2⟩)).weight_pos).2 hle1 hle2
  · by_cases h2 : r₂ = m_idx
    · obtain ⟨hup, huq, hC2r1⟩ := hkeep ⟨r₁, h1⟩
      rw [h2, hmerged, hC2r1]
      unfold clusterDelta mergeCluster
      rw [wardDelta_symm]
      have hle1 : Δ₁ ≤ clusterDelta (C₁ p) (C₁ (embed ⟨r₁, h1⟩)) :=
        hmin1.2.2 p (embed ⟨r₁, h1⟩) (Ne.symm hup)
      have hle2 : Δ₁ ≤ clusterDelta (C₁ q) (C₁ (embed ⟨r₁, h1⟩)) :=
        hmin1.2.2 q (embed ⟨r₁, h1⟩) (Ne.symm huq)
      rw [← hmin1.2.1] at hle1 hle2 ⊢
      exact (thm_5a_lance_williams_ward_monotone (C₁ p).weight (C₁ q).weight
        (C₁ (embed ⟨r₁, h1⟩)).weight (C₁ p).mean (C₁ q).mean (C₁ (embed ⟨r₁, h1⟩)).mean
        (C₁ p).weight_pos (C₁ q).weight_pos (C₁ (embed ⟨r₁, h1⟩)).weight_pos).2 hle1 hle2
    · obtain ⟨_, _, hC2r1⟩ := hkeep ⟨r₁, h1⟩
      obtain ⟨_, _, hC2r2⟩ := hkeep ⟨r₂, h2⟩
      rw [hC2r1, hC2r2]
      have hne : embed ⟨r₁, h1⟩ ≠ embed ⟨r₂, h2⟩ := fun heq =>
        hmin2.1 (congrArg Subtype.val (hinj heq))
      exact hmin1.2.2 _ _ hne

theorem thm_5a_greedy_ward_sequence_monotone {D m : ℕ}
    (size : Fin (m + 1) → ℕ)
    (state : ∀ t : Fin (m + 1), Fin (size t) → WardCluster D)
    (Δ : Fin m → ℝ)
    (hstep : ∀ t : Fin m,
      WardGreedyTransition (state t.castSucc) (state t.succ) (Δ t)) :
    ∀ t₁ t₂ : Fin m, t₁ ≤ t₂ → Δ t₁ ≤ Δ t₂ := by
  have hadj : ∀ (k : ℕ) (hk : k + 1 < m), Δ ⟨k, by omega⟩ ≤ Δ ⟨k + 1, hk⟩ := by
    intro k hk
    have hs1 := hstep ⟨k, by omega⟩
    have hs2 := hstep ⟨k + 1, hk⟩
    have heq : (⟨k, by omega⟩ : Fin m).succ = (⟨k + 1, hk⟩ : Fin m).castSucc := by
      ext; rfl
    rw [heq] at hs1
    exact ward_greedy_step_le _ _ _ _ _ hs1 hs2
  intro t₁ t₂ hle
  obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le hle
  induction d generalizing t₂ with
  | zero =>
    have ht : t₁ = t₂ := Fin.ext (by omega)
    rw [ht]
  | succ d ih =>
    have ht2_lt : t₂.val < m := t₂.isLt
    have hprev_lt : t₁.val + d < m := by omega
    have hstep_le : Δ ⟨t₁.val + d, hprev_lt⟩ ≤ Δ t₂ := by
      have h2 := hadj (t₁.val + d) (by omega)
      have heq2 : (⟨t₁.val + d + 1, by omega⟩ : Fin m) = t₂ := Fin.ext (by dsimp only; omega)
      rw [heq2] at h2
      exact h2
    exact (ih ⟨t₁.val + d, hprev_lt⟩ (by change t₁.val ≤ t₁.val + d; omega) rfl).trans hstep_le

theorem thm_5a_raht_ac_energy_and_support {n D : ℕ}
    (A B : Finset (Fin n)) (X : Fin n → Fin D → ℝ)
    (hA : A.Nonempty) (hB : B.Nonempty) (hdisj : Disjoint A B) :
    vecSqNorm (rahtAC A B) = 1 ∧
    (∑ i : Fin n, rahtAC A B i) = 0 ∧
    (∑ d : Fin D, (∑ i : Fin n, rahtAC A B i * X i d) ^ 2) =
      wardDelta (A.card : ℝ) (clusterMean X A) (B.card : ℝ) (clusterMean X B) ∧
    (∀ i : Fin n, rahtAC A B i ≠ 0 ↔ i ∈ A ∪ B) := by
  set wA : ℝ := (A.card : ℝ)
  set wB : ℝ := (B.card : ℝ)
  have hwA : 0 < wA := Nat.cast_pos.mpr hA.card_pos
  have hwB : 0 < wB := Nat.cast_pos.mpr hB.card_pos
  have hwAB : 0 < wA + wB := by linarith
  set cA : ℝ := Real.sqrt (wB / (wA * (wA + wB)))
  set cB : ℝ := Real.sqrt (wA / (wB * (wA + wB)))
  have hcA_pos : 0 < cA := Real.sqrt_pos.mpr (div_pos hwB (mul_pos hwA hwAB))
  have hcB_pos : 0 < cB := Real.sqrt_pos.mpr (div_pos hwA (mul_pos hwB hwAB))
  have hcA_sq : cA ^ 2 = wB / (wA * (wA + wB)) :=
    Real.sq_sqrt (div_nonneg (le_of_lt hwB) (le_of_lt (mul_pos hwA hwAB)))
  have hcB_sq : cB ^ 2 = wA / (wB * (wA + wB)) :=
    Real.sq_sqrt (div_nonneg (le_of_lt hwA) (le_of_lt (mul_pos hwB hwAB)))
  have hnotA_of_B : ∀ i ∈ B, i ∉ A := fun i hiB hiA =>
    Finset.disjoint_left.mp hdisj hiA hiB
  have hsum_split : ∀ f : Fin n → ℝ, (∀ i, i ∉ A ∪ B → f i = 0) →
      ∑ i : Fin n, f i = (∑ i ∈ A, f i) + (∑ i ∈ B, f i) := by
    intro f hzero
    rw [← Finset.sum_union hdisj]
    symm
    exact Finset.sum_subset (Finset.subset_univ _) fun i _ hi => hzero i hi
  -- 1. Unit norm
  have hnorm : vecSqNorm (rahtAC A B) = 1 := by
    unfold vecSqNorm
    rw [hsum_split (fun i => (rahtAC A B i) ^ 2) (fun i hi => by
      have h1 : i ∉ A := fun h => hi (Finset.mem_union_left B h)
      have h2 : i ∉ B := fun h => hi (Finset.mem_union_right A h)
      simp [rahtAC, h1, h2])]
    have hSA : ∑ i ∈ A, (rahtAC A B i) ^ 2 = wA * cA ^ 2 := by
      have : ∑ i ∈ A, (rahtAC A B i) ^ 2 = ∑ _i ∈ A, cA ^ 2 :=
        Finset.sum_congr rfl fun i hi => by simp [rahtAC, hi, cA, wA, wB]
      rw [this, Finset.sum_const, nsmul_eq_mul]
    have hSB : ∑ i ∈ B, (rahtAC A B i) ^ 2 = wB * cB ^ 2 := by
      have : ∑ i ∈ B, (rahtAC A B i) ^ 2 = ∑ _i ∈ B, cB ^ 2 :=
        Finset.sum_congr rfl fun i hi => by simp [rahtAC, hi, hnotA_of_B i hi, cB, wA, wB]
      rw [this, Finset.sum_const, nsmul_eq_mul]
    rw [hSA, hSB, hcA_sq, hcB_sq]
    have h1 : wA ≠ 0 := ne_of_gt hwA
    have h2 : wB ≠ 0 := ne_of_gt hwB
    have h3 : wA + wB ≠ 0 := ne_of_gt hwAB
    field_simp [h1, h2, h3]; ring
  -- 2. Zero sum (orthogonal to DC)
  have hzero_sum : ∑ i : Fin n, rahtAC A B i = 0 := by
    rw [hsum_split (rahtAC A B) (fun i hi => by
      have h1 : i ∉ A := fun h => hi (Finset.mem_union_left B h)
      have h2 : i ∉ B := fun h => hi (Finset.mem_union_right A h)
      simp [rahtAC, h1, h2])]
    have hSA : ∑ i ∈ A, rahtAC A B i = -(wA * cA) := by
      have : ∑ i ∈ A, rahtAC A B i = ∑ _i ∈ A, (-cA) :=
        Finset.sum_congr rfl fun i hi => by simp [rahtAC, hi, cA, wA, wB]
      rw [this, Finset.sum_const, nsmul_eq_mul]; ring
    have hSB : ∑ i ∈ B, rahtAC A B i = wB * cB := by
      have : ∑ i ∈ B, rahtAC A B i = ∑ _i ∈ B, cB :=
        Finset.sum_congr rfl fun i hi => by simp [rahtAC, hi, hnotA_of_B i hi, cB, wA, wB]
      rw [this, Finset.sum_const, nsmul_eq_mul]
    rw [hSA, hSB]
    have heq_sq : (wA * cA) ^ 2 = (wB * cB) ^ 2 := by
      rw [mul_pow, mul_pow, hcA_sq, hcB_sq]
      have h1 : wA ≠ 0 := ne_of_gt hwA
      have h2 : wB ≠ 0 := ne_of_gt hwB
      have h3 : wA + wB ≠ 0 := ne_of_gt hwAB
      field_simp [h1, h2, h3]
    have hpos1 : 0 ≤ wA * cA := le_of_lt (mul_pos hwA hcA_pos)
    have hpos2 : 0 ≤ wB * cB := le_of_lt (mul_pos hwB hcB_pos)
    have heq : wA * cA = wB * cB := by nlinarith
    linarith
  -- 3. Exact Ward energy identity
  have henergy : (∑ d : Fin D, (∑ i : Fin n, rahtAC A B i * X i d) ^ 2) =
      wardDelta wA (clusterMean X A) wB (clusterMean X B) := by
    unfold wardDelta clusterMean
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun d _ => ?_
    rw [hsum_split (fun i => rahtAC A B i * X i d) (fun i hi => by
      have h1 : i ∉ A := fun h => hi (Finset.mem_union_left B h)
      have h2 : i ∉ B := fun h => hi (Finset.mem_union_right A h)
      simp [rahtAC, h1, h2])]
    have hSA : ∑ i ∈ A, rahtAC A B i * X i d = (-cA) * ∑ i ∈ A, X i d := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i hi => by simp [rahtAC, hi, cA, wA, wB]
    have hSB : ∑ i ∈ B, rahtAC A B i * X i d = cB * ∑ i ∈ B, X i d := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i hi => by simp [rahtAC, hi, hnotA_of_B i hi, cB, wA, wB]
    rw [hSA, hSB]
    have hprod_eq : cA * cB = 1 / (wA + wB) := by
      have hsq : (cA * cB) ^ 2 = (1 / (wA + wB)) ^ 2 := by
        rw [mul_pow, hcA_sq, hcB_sq]
        have h1 : wA ≠ 0 := ne_of_gt hwA
        have h2 : wB ≠ 0 := ne_of_gt hwB
        have h3 : wA + wB ≠ 0 := ne_of_gt hwAB
        field_simp [h1, h2, h3]
      have hp1 : 0 ≤ cA * cB := le_of_lt (mul_pos hcA_pos hcB_pos)
      have hp2 : 0 ≤ 1 / (wA + wB) := le_of_lt (div_pos one_pos hwAB)
      nlinarith
    set SA := ∑ i ∈ A, X i d
    set SB := ∑ i ∈ B, X i d
    have h1 : wA ≠ 0 := ne_of_gt hwA
    have h2 : wB ≠ 0 := ne_of_gt hwB
    have h3 : wA + wB ≠ 0 := ne_of_gt hwAB
    calc ((-cA) * SA + cB * SB) ^ 2
        = cA ^ 2 * SA ^ 2 - 2 * (cA * cB) * SA * SB + cB ^ 2 * SB ^ 2 := by ring
      _ = (wB / (wA * (wA + wB))) * SA ^ 2 - 2 * (1 / (wA + wB)) * SA * SB +
          (wA / (wB * (wA + wB))) * SB ^ 2 := by rw [hcA_sq, hcB_sq, hprod_eq]
      _ = wA * wB / (wA + wB) * (SA / wA - SB / wB) ^ 2 := by
          field_simp [h1, h2, h3]; ring
  -- 4. Exact support characterization
  have hsupp : ∀ i : Fin n, rahtAC A B i ≠ 0 ↔ i ∈ A ∪ B := by
    intro i
    constructor
    · intro hne
      by_contra hnot
      have h1 : i ∉ A := fun h => hnot (Finset.mem_union_left B h)
      have h2 : i ∉ B := fun h => hnot (Finset.mem_union_right A h)
      exact hne (by simp [rahtAC, h1, h2])
    · intro hmem
      rcases Finset.mem_union.mp hmem with hA_i | hB_i
      · simp only [rahtAC, hA_i, ↓reduceIte]
        exact neg_ne_zero.mpr (ne_of_gt hcA_pos)
      · simp only [rahtAC, hB_i, hnotA_of_B i hB_i, ↓reduceIte]
        exact ne_of_gt hcB_pos
  exact ⟨hnorm, hzero_sum, henergy, hsupp⟩

theorem thm_5a_raht_ac_pairwise_orthogonal {n : ℕ}
    (A₁ B₁ A₂ B₂ : Finset (Fin n))
    (hA₁ : A₁.Nonempty) (hB₁ : B₁.Nonempty) (hdisj₁ : Disjoint A₁ B₁)
    (hA₂ : A₂.Nonempty) (hB₂ : B₂.Nonempty) (hdisj₂ : Disjoint A₂ B₂)
    (hlaminar : Disjoint (A₁ ∪ B₁) (A₂ ∪ B₂) ∨ A₁ ∪ B₁ ⊆ A₂ ∨ A₁ ∪ B₁ ⊆ B₂) :
    vecInner (rahtAC A₁ B₁) (rahtAC A₂ B₂) = 0 := by
  have h1 := thm_5a_raht_ac_energy_and_support (D := 0) A₁ B₁ (fun _ => Fin.elim0) hA₁ hB₁ hdisj₁
  have h2 := thm_5a_raht_ac_energy_and_support (D := 0) A₂ B₂ (fun _ => Fin.elim0) hA₂ hB₂ hdisj₂
  have hzero₁ : ∑ i : Fin n, rahtAC A₁ B₁ i = 0 := h1.2.1
  have hsupp₁ : ∀ i : Fin n, rahtAC A₁ B₁ i ≠ 0 ↔ i ∈ A₁ ∪ B₁ := h1.2.2.2
  have hsupp₂ : ∀ i : Fin n, rahtAC A₂ B₂ i ≠ 0 ↔ i ∈ A₂ ∪ B₂ := h2.2.2.2
  unfold vecInner
  rcases hlaminar with hdisj | hsubA | hsubB
  · refine Finset.sum_eq_zero fun i _ => ?_
    by_cases hi₁ : i ∈ A₁ ∪ B₁
    · have hi₂ : i ∉ A₂ ∪ B₂ := Finset.disjoint_left.mp hdisj hi₁
      have h0 : rahtAC A₂ B₂ i = 0 := by
        by_contra hne; exact hi₂ ((hsupp₂ i).mp hne)
      rw [h0, mul_zero]
    · have h0 : rahtAC A₁ B₁ i = 0 := by
        by_contra hne; exact hi₁ ((hsupp₁ i).mp hne)
      rw [h0, zero_mul]
  · set c := -Real.sqrt ((B₂.card : ℝ) / ((A₂.card : ℝ) * ((A₂.card : ℝ) + (B₂.card : ℝ))))
    have hpt : ∀ i : Fin n, rahtAC A₁ B₁ i * rahtAC A₂ B₂ i = rahtAC A₁ B₁ i * c := by
      intro i
      by_cases hi₁ : i ∈ A₁ ∪ B₁
      · have hiA₂ : i ∈ A₂ := hsubA hi₁
        simp only [rahtAC, hiA₂, ↓reduceIte, c]
      · have h0 : rahtAC A₁ B₁ i = 0 := by
          by_contra hne; exact hi₁ ((hsupp₁ i).mp hne)
        rw [h0, zero_mul, zero_mul]
    simp_rw [hpt, ← Finset.sum_mul, hzero₁, zero_mul]
  · set c := Real.sqrt ((A₂.card : ℝ) / ((B₂.card : ℝ) * ((A₂.card : ℝ) + (B₂.card : ℝ))))
    have hpt : ∀ i : Fin n, rahtAC A₁ B₁ i * rahtAC A₂ B₂ i = rahtAC A₁ B₁ i * c := by
      intro i
      by_cases hi₁ : i ∈ A₁ ∪ B₁
      · have hiB₂ : i ∈ B₂ := hsubB hi₁
        have hiNotA₂ : i ∉ A₂ := fun h => Finset.disjoint_left.mp hdisj₂ h hiB₂
        simp only [rahtAC, hiNotA₂, hiB₂, ↓reduceIte, c]
      · have h0 : rahtAC A₁ B₁ i = 0 := by
          by_contra hne; exact hi₁ ((hsupp₁ i).mp hne)
        rw [h0, zero_mul, zero_mul]
    simp_rw [hpt, ← Finset.sum_mul, hzero₁, zero_mul]

private noncomputable def dcProj {n : ℕ} (A : Finset (Fin n)) (x : Fin n → ℝ) (i : Fin n) : ℝ :=
  if i ∈ A then (∑ j ∈ A, x j) / (A.card : ℝ) else 0

private noncomputable def clusterSSE {n : ℕ} (A : Finset (Fin n)) (x : Fin n → ℝ) : ℝ :=
  ∑ i ∈ A, (x i - (∑ j ∈ A, x j) / (A.card : ℝ)) ^ 2

private lemma fin_sum_telescope : ∀ {m : ℕ} (g : Fin (m + 1) → ℝ),
    ∑ t : Fin m, (g t.succ - g t.castSucc) = g (Fin.last m) - g 0
  | 0, g => by simp
  | m + 1, g => by
    rw [Fin.sum_univ_castSucc]
    have ih := fin_sum_telescope (fun s : Fin (m + 1) => g s.castSucc)
    have h1 : ∀ t : Fin m, g t.castSucc.succ - g t.castSucc.castSucc =
        g t.succ.castSucc - g t.castSucc.castSucc := fun t => by
      congr 1
    simp_rw [h1]
    rw [ih]
    have h0 : g (0 : Fin (m + 1)).castSucc = g 0 := congrArg g (Fin.ext rfl)
    have hlast : g (Fin.last m).succ = g (Fin.last (m + 1)) := congrArg g (Fin.ext rfl)
    linarith

private lemma finset_sum_merge_step {n : ℕ}
    (P : Finset (Finset (Fin n))) (A B : Finset (Fin n))
    (hA : A ∈ P) (hB : B ∈ P) (hAB : A ≠ B)
    (hnot : A ∪ B ∉ (P.erase A).erase B) (F : Finset (Fin n) → ℝ) :
    (∑ C ∈ insert (A ∪ B) ((P.erase A).erase B), F C) - (∑ C ∈ P, F C) =
      F (A ∪ B) - F A - F B := by
  have hB_erase : B ∈ P.erase A := Finset.mem_erase.mpr ⟨hAB.symm, hB⟩
  have h1 : ∑ C ∈ insert (A ∪ B) ((P.erase A).erase B), F C =
      F (A ∪ B) + ∑ C ∈ (P.erase A).erase B, F C := Finset.sum_insert hnot
  have h2 : F B + ∑ C ∈ (P.erase A).erase B, F C = ∑ C ∈ P.erase A, F C :=
    Finset.add_sum_erase (P.erase A) F hB_erase
  have h3 : F A + ∑ C ∈ P.erase A, F C = ∑ C ∈ P, F C :=
    Finset.add_sum_erase P F hA
  linarith

private lemma raht_step_synthesis_and_sse {n : ℕ}
    (A B : Finset (Fin n)) (x : Fin n → ℝ)
    (hA : A.Nonempty) (hB : B.Nonempty) (hdisj : Disjoint A B) :
    (∀ i : Fin n, dcProj A x i + dcProj B x i - dcProj (A ∪ B) x i =
      rahtAC A B i * vecInner (rahtAC A B) x) ∧
    clusterSSE (A ∪ B) x - clusterSSE A x - clusterSSE B x =
      (vecInner (rahtAC A B) x) ^ 2 := by
  set wA : ℝ := (A.card : ℝ)
  set wB : ℝ := (B.card : ℝ)
  have hwA : 0 < wA := Nat.cast_pos.mpr hA.card_pos
  have hwB : 0 < wB := Nat.cast_pos.mpr hB.card_pos
  have hwAB : 0 < wA + wB := by linarith
  have hwA_ne : wA ≠ 0 := ne_of_gt hwA
  have hwB_ne : wB ≠ 0 := ne_of_gt hwB
  have hwAB_ne : wA + wB ≠ 0 := ne_of_gt hwAB
  set cA : ℝ := Real.sqrt (wB / (wA * (wA + wB)))
  set cB : ℝ := Real.sqrt (wA / (wB * (wA + wB)))
  have hcA_pos : 0 < cA := Real.sqrt_pos.mpr (div_pos hwB (mul_pos hwA hwAB))
  have hcB_pos : 0 < cB := Real.sqrt_pos.mpr (div_pos hwA (mul_pos hwB hwAB))
  have hcA_sq : cA ^ 2 = wB / (wA * (wA + wB)) :=
    Real.sq_sqrt (div_nonneg (le_of_lt hwB) (le_of_lt (mul_pos hwA hwAB)))
  have hcB_sq : cB ^ 2 = wA / (wB * (wA + wB)) :=
    Real.sq_sqrt (div_nonneg (le_of_lt hwA) (le_of_lt (mul_pos hwB hwAB)))
  have hcAB : cA * cB = 1 / (wA + wB) := by
    have hsq : (cA * cB) ^ 2 = (1 / (wA + wB)) ^ 2 := by
      rw [mul_pow, hcA_sq, hcB_sq]; field_simp [hwA_ne, hwB_ne, hwAB_ne]
    have hp1 : 0 ≤ cA * cB := le_of_lt (mul_pos hcA_pos hcB_pos)
    have hp2 : 0 ≤ 1 / (wA + wB) := le_of_lt (div_pos one_pos hwAB)
    nlinarith
  have hnotA_of_B : ∀ i ∈ B, i ∉ A := fun i hiB hiA => Finset.disjoint_left.mp hdisj hiA hiB
  set SA := ∑ j ∈ A, x j
  set SB := ∑ j ∈ B, x j
  have hcard_un : ((A ∪ B).card : ℝ) = wA + wB := by
    rw [Finset.card_union_of_disjoint hdisj, Nat.cast_add]
  have hsum_un : ∑ j ∈ A ∪ B, x j = SA + SB := Finset.sum_union hdisj
  have hinner : vecInner (rahtAC A B) x = (-cA) * SA + cB * SB := by
    unfold vecInner
    have hsplit : ∑ i : Fin n, rahtAC A B i * x i =
        (∑ i ∈ A, rahtAC A B i * x i) + (∑ i ∈ B, rahtAC A B i * x i) := by
      rw [← Finset.sum_union hdisj]
      symm
      refine Finset.sum_subset (Finset.subset_univ _) fun i _ hi => ?_
      have h1 : i ∉ A := fun h => hi (Finset.mem_union_left B h)
      have h2 : i ∉ B := fun h => hi (Finset.mem_union_right A h)
      simp [rahtAC, h1, h2]
    rw [hsplit]
    have hSA : ∑ i ∈ A, rahtAC A B i * x i = (-cA) * SA := by
      dsimp only [SA]; rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i hi => by simp only [rahtAC, hi, ↓reduceIte, cA, wA, wB]
    have hSB : ∑ i ∈ B, rahtAC A B i * x i = cB * SB := by
      dsimp only [SB]; rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i hi => by
        simp only [rahtAC, hi, hnotA_of_B i hi, ↓reduceIte, cB, wA, wB]
    rw [hSA, hSB]
  refine ⟨?_, ?_⟩
  · intro i
    rw [hinner]
    by_cases hiA : i ∈ A
    · have hiNotB : i ∉ B := fun h => Finset.disjoint_left.mp hdisj hiA h
      have hiAB : i ∈ A ∪ B := Finset.mem_union_left B hiA
      simp only [dcProj, rahtAC, hiA, hiNotB, hiAB, ↓reduceIte, hsum_un, hcard_un, SA, SB, cA, wA, wB]
      calc SA / wA + 0 - (SA + SB) / (wA + wB)
          = (wB / (wA * (wA + wB))) * SA - (1 / (wA + wB)) * SB := by
            field_simp [hwA_ne, hwAB_ne]; ring
        _ = cA ^ 2 * SA - (cA * cB) * SB := by rw [hcA_sq, hcAB]
        _ = -cA * (-cA * SA + cB * SB) := by ring
    · by_cases hiB : i ∈ B
      · have hiAB : i ∈ A ∪ B := Finset.mem_union_right A hiB
        simp only [dcProj, rahtAC, hiA, hiB, hiAB, ↓reduceIte, hsum_un, hcard_un, SA, SB, cB, wA, wB]
        calc 0 + SB / wB - (SA + SB) / (wA + wB)
            = -(1 / (wA + wB)) * SA + (wA / (wB * (wA + wB))) * SB := by
              field_simp [hwB_ne, hwAB_ne]; ring
          _ = -(cA * cB) * SA + cB ^ 2 * SB := by rw [hcB_sq, hcAB]
          _ = cB * (-cA * SA + cB * SB) := by ring
      · have hiNotAB : i ∉ A ∪ B := fun h => (Finset.mem_union.mp h).elim hiA hiB
        simp only [dcProj, rahtAC, hiA, hiB, hiNotAB, ↓reduceIte]
        ring
  · unfold clusterSSE
    rw [Finset.sum_union hdisj, hsum_un, hcard_un]
    set μA := SA / wA
    set μB := SB / wB
    set μAB := (SA + SB) / (wA + wB)
    have hsplitA : ∑ i ∈ A, (x i - μAB) ^ 2 =
        (∑ i ∈ A, (x i - μA) ^ 2) + wA * (μA - μAB) ^ 2 := by
      have hpt : ∀ i ∈ A, (x i - μAB) ^ 2 =
          (x i - μA) ^ 2 + 2 * (μA - μAB) * (x i - μA) + (μA - μAB) ^ 2 := fun i _ => by ring
      rw [Finset.sum_congr rfl hpt, Finset.sum_add_distrib, Finset.sum_add_distrib,
          ← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul,
          Finset.sum_const, nsmul_eq_mul]
      have h0 : SA - wA * μA = 0 := by dsimp only [μA]; field_simp [hwA_ne]; ring
      dsimp only [SA, wA] at h0 ⊢
      rw [h0]; ring
    have hsplitB : ∑ i ∈ B, (x i - μAB) ^ 2 =
        (∑ i ∈ B, (x i - μB) ^ 2) + wB * (μB - μAB) ^ 2 := by
      have hpt : ∀ i ∈ B, (x i - μAB) ^ 2 =
          (x i - μB) ^ 2 + 2 * (μB - μAB) * (x i - μB) + (μB - μAB) ^ 2 := fun i _ => by ring
      rw [Finset.sum_congr rfl hpt, Finset.sum_add_distrib, Finset.sum_add_distrib,
          ← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul,
          Finset.sum_const, nsmul_eq_mul]
      have h0 : SB - wB * μB = 0 := by dsimp only [μB]; field_simp [hwB_ne]; ring
      dsimp only [SB, wB] at h0 ⊢
      rw [h0]; ring
    rw [hsplitA, hsplitB, hinner]
    calc (∑ i ∈ A, (x i - μA) ^ 2) + wA * (μA - μAB) ^ 2 +
            ((∑ i ∈ B, (x i - μB) ^ 2) + wB * (μB - μAB) ^ 2) -
          (∑ i ∈ A, (x i - μA) ^ 2) - (∑ i ∈ B, (x i - μB) ^ 2)
        = wA * (SA / wA - (SA + SB) / (wA + wB)) ^ 2 +
            wB * (SB / wB - (SA + SB) / (wA + wB)) ^ 2 := by dsimp only [μA, μB, μAB]; ring
      _ = (wB / (wA * (wA + wB))) * SA ^ 2 - 2 * (1 / (wA + wB)) * SA * SB +
            (wA / (wB * (wA + wB))) * SB ^ 2 := by field_simp [hwA_ne, hwB_ne, hwAB_ne]; ring
      _ = cA ^ 2 * SA ^ 2 - 2 * (cA * cB) * SA * SB + cB ^ 2 * SB ^ 2 := by
            rw [hcA_sq, hcB_sq, hcAB]
      _ = (-cA * SA + cB * SB) ^ 2 := by ring

private lemma valid_tree_invariants {n m : ℕ} (T : ValidRAHTMergeTree n m) :
    ∀ (k : ℕ) (hk : k ≤ m),
      (∀ C ∈ T.part ⟨k, Nat.lt_succ_of_le hk⟩, C.Nonempty) ∧
      (∀ C₁ ∈ T.part ⟨k, Nat.lt_succ_of_le hk⟩, ∀ C₂ ∈ T.part ⟨k, Nat.lt_succ_of_le hk⟩,
        C₁ ≠ C₂ → Disjoint C₁ C₂) ∧
      (T.part ⟨k, Nat.lt_succ_of_le hk⟩).card + k = n := by
  intro k
  induction k with
  | zero =>
    intro hk
    have h0 : (⟨0, Nat.lt_succ_of_le hk⟩ : Fin (m + 1)) = 0 := Fin.ext rfl
    rw [h0, T.init_singletons]
    refine ⟨?_, ?_, ?_⟩
    · intro C hC
      rcases Finset.mem_image.mp hC with ⟨i, _, rfl⟩
      exact Finset.singleton_nonempty i
    · intro C₁ hC₁ C₂ hC₂ hne
      rcases Finset.mem_image.mp hC₁ with ⟨i, _, rfl⟩
      rcases Finset.mem_image.mp hC₂ with ⟨j, _, rfl⟩
      exact Finset.disjoint_singleton.mpr fun hij => hne (by rw [hij])
    · rw [Finset.card_image_of_injective _ Finset.singleton_injective,
          Finset.card_univ, Fintype.card_fin, Nat.add_zero]
  | succ k ih =>
    intro hk1
    obtain ⟨hne_k, hdisj_k, hcard_k⟩ := ih (Nat.le_of_succ_le hk1)
    set t : Fin m := ⟨k, hk1⟩
    have hcast : t.castSucc = ⟨k, Nat.lt_succ_of_le (Nat.le_of_succ_le hk1)⟩ := Fin.ext rfl
    have hsucc : t.succ = ⟨k + 1, Nat.lt_succ_of_le hk1⟩ := Fin.ext rfl
    have hL_mem : T.left t ∈ T.part ⟨k, Nat.lt_succ_of_le (Nat.le_of_succ_le hk1)⟩ := by
      rw [← hcast]; exact T.left_mem t
    have hR_mem : T.right t ∈ T.part ⟨k, Nat.lt_succ_of_le (Nat.le_of_succ_le hk1)⟩ := by
      rw [← hcast]; exact T.right_mem t
    have hL_ne : (T.left t).Nonempty := hne_k _ hL_mem
    have hLR_ne : (T.left t ∪ T.right t).Nonempty := hL_ne.mono Finset.subset_union_left
    set rem := ((T.part t.castSucc).erase (T.left t)).erase (T.right t)
    have hrem_disj_LR : ∀ C ∈ rem, Disjoint (T.left t ∪ T.right t) C := by
      intro C hC
      have hC1 : C ≠ T.right t ∧ C ∈ (T.part t.castSucc).erase (T.left t) :=
        Finset.mem_erase.mp hC
      have hC2 : C ≠ T.left t ∧ C ∈ T.part t.castSucc := Finset.mem_erase.mp hC1.2
      rw [hcast] at hC2
      exact Finset.disjoint_union_left.mpr
        ⟨hdisj_k _ hL_mem _ hC2.2 hC2.1.symm, hdisj_k _ hR_mem _ hC2.2 hC1.1.symm⟩
    have hnot_mem : T.left t ∪ T.right t ∉ rem := by
      intro hmem
      have hd := hrem_disj_LR _ hmem
      rcases hLR_ne with ⟨x, hx⟩
      exact Finset.disjoint_left.mp hd hx hx
    rw [← hsucc, T.step_update t]
    refine ⟨?_, ?_, ?_⟩
    · intro C hC
      rcases Finset.mem_insert.mp hC with rfl | hCrem
      · exact hLR_ne
      · have hCmem : C ∈ T.part ⟨k, Nat.lt_succ_of_le (Nat.le_of_succ_le hk1)⟩ := by
          rw [← hcast]
          exact (Finset.mem_erase.mp (Finset.mem_erase.mp hCrem).2).2
        exact hne_k C hCmem
    · intro C₁ hC₁ C₂ hC₂ hne
      rcases Finset.mem_insert.mp hC₁ with rfl | h₁ <;>
        rcases Finset.mem_insert.mp hC₂ with rfl | h₂
      · exact (hne rfl).elim
      · exact hrem_disj_LR C₂ h₂
      · exact (hrem_disj_LR C₁ h₁).symm
      · have hm₁ : C₁ ∈ T.part ⟨k, Nat.lt_succ_of_le (Nat.le_of_succ_le hk1)⟩ := by
          rw [← hcast]; exact (Finset.mem_erase.mp (Finset.mem_erase.mp h₁).2).2
        have hm₂ : C₂ ∈ T.part ⟨k, Nat.lt_succ_of_le (Nat.le_of_succ_le hk1)⟩ := by
          rw [← hcast]; exact (Finset.mem_erase.mp (Finset.mem_erase.mp h₂).2).2
        exact hdisj_k C₁ hm₁ C₂ hm₂ hne
    · have hcard_ins : (insert (T.left t ∪ T.right t) rem).card = rem.card + 1 :=
        Finset.card_insert_of_notMem hnot_mem
      have hR_in : T.right t ∈ (T.part t.castSucc).erase (T.left t) :=
        Finset.mem_erase.mpr ⟨(T.left_ne_right t).symm, T.right_mem t⟩
      have hcard_e2 : rem.card + 1 = ((T.part t.castSucc).erase (T.left t)).card :=
        Finset.card_erase_add_one hR_in
      have hcard_e1 : ((T.part t.castSucc).erase (T.left t)).card + 1 = (T.part t.castSucc).card :=
        Finset.card_erase_add_one (T.left_mem t)
      have hcard_eq : (insert (T.left t ∪ T.right t) rem).card + 1 =
          (T.part ⟨k, Nat.lt_succ_of_le (Nat.le_of_succ_le hk1)⟩).card := by
        rw [hcard_ins, hcard_e2, hcard_e1, hcast]
      change (insert (T.left t ∪ T.right t) rem).card + (k + 1) = n
      omega

private lemma valid_tree_step_props {n m : ℕ} (T : ValidRAHTMergeTree n m) (t : Fin m) :
    (T.left t).Nonempty ∧ (T.right t).Nonempty ∧ Disjoint (T.left t) (T.right t) ∧
    (T.left t ∪ T.right t ∉ ((T.part t.castSucc).erase (T.left t)).erase (T.right t)) := by
  obtain ⟨hne, hdisj, _⟩ := valid_tree_invariants T t.val (Nat.le_of_lt t.isLt)
  have hcast : t.castSucc = ⟨t.val, Nat.lt_succ_of_le (Nat.le_of_lt t.isLt)⟩ := Fin.ext rfl
  have hL_mem : T.left t ∈ T.part ⟨t.val, Nat.lt_succ_of_le (Nat.le_of_lt t.isLt)⟩ := by
    rw [← hcast]; exact T.left_mem t
  have hR_mem : T.right t ∈ T.part ⟨t.val, Nat.lt_succ_of_le (Nat.le_of_lt t.isLt)⟩ := by
    rw [← hcast]; exact T.right_mem t
  have hL_ne := hne _ hL_mem
  have hR_ne := hne _ hR_mem
  have hLR_disj := hdisj _ hL_mem _ hR_mem (T.left_ne_right t)
  have hnot : T.left t ∪ T.right t ∉ ((T.part t.castSucc).erase (T.left t)).erase (T.right t) := by
    intro hmem
    have h1 := Finset.mem_erase.mp hmem
    have h2 := Finset.mem_erase.mp h1.2
    rw [hcast] at h2
    have hd := hdisj _ h2.2 _ hL_mem h2.1
    rcases hL_ne with ⟨x, hx⟩
    exact Finset.disjoint_left.mp hd (Finset.mem_union_left _ hx) hx
  exact ⟨hL_ne, hR_ne, hLR_disj, hnot⟩

private lemma valid_tree_laminar {n m : ℕ} (T : ValidRAHTMergeTree n m) (t₁ : Fin m) :
    ∀ (k : ℕ) (hk : k ≤ m), t₁.val + 1 ≤ k →
      ∀ C ∈ T.part ⟨k, Nat.lt_succ_of_le hk⟩,
        Disjoint (T.left t₁ ∪ T.right t₁) C ∨ T.left t₁ ∪ T.right t₁ ⊆ C := by
  intro k
  induction k with
  | zero => intro _ hle; omega
  | succ k ih =>
    intro hk1 hle C hC
    by_cases hbase : k = t₁.val
    · subst hbase
      have hsucc : t₁.succ = ⟨t₁.val + 1, Nat.lt_succ_of_le hk1⟩ := Fin.ext rfl
      obtain ⟨_, hdisj, _⟩ := valid_tree_invariants T (t₁.val + 1) hk1
      have hM_mem : T.left t₁ ∪ T.right t₁ ∈ T.part ⟨t₁.val + 1, Nat.lt_succ_of_le hk1⟩ := by
        rw [← hsucc, T.step_update t₁]; exact Finset.mem_insert_self _ _
      by_cases hEq : C = T.left t₁ ∪ T.right t₁
      · exact Or.inr (by rw [hEq])
      · exact Or.inl (hdisj _ hM_mem C hC (Ne.symm hEq))
    · have hle' : t₁.val + 1 ≤ k := by omega
      have hk : k ≤ m := Nat.le_of_succ_le hk1
      set t : Fin m := ⟨k, hk1⟩
      have hcast : t.castSucc = ⟨k, Nat.lt_succ_of_le hk⟩ := Fin.ext rfl
      have hsucc : t.succ = ⟨k + 1, Nat.lt_succ_of_le hk1⟩ := Fin.ext rfl
      rw [← hsucc, T.step_update t] at hC
      rcases Finset.mem_insert.mp hC with rfl | hCrem
      · have hL_mem : T.left t ∈ T.part ⟨k, Nat.lt_succ_of_le hk⟩ := by
          rw [← hcast]; exact T.left_mem t
        have hR_mem : T.right t ∈ T.part ⟨k, Nat.lt_succ_of_le hk⟩ := by
          rw [← hcast]; exact T.right_mem t
        rcases ih hk hle' (T.left t) hL_mem with hLd | hLs
        · rcases ih hk hle' (T.right t) hR_mem with hRd | hRs
          · exact Or.inl (Finset.disjoint_union_right.mpr ⟨hLd, hRd⟩)
          · exact Or.inr (hRs.trans Finset.subset_union_right)
        · exact Or.inr (hLs.trans Finset.subset_union_left)
      · have hCmem : C ∈ T.part ⟨k, Nat.lt_succ_of_le hk⟩ := by
          rw [← hcast]; exact (Finset.mem_erase.mp (Finset.mem_erase.mp hCrem).2).2
        exact ih hk hle' C hCmem

theorem thm_5a_raht_tree_orthonormal_parseval_synthesis {n m D : ℕ}
    (T : ValidRAHTMergeTree n m) (X : Fin n → Fin D → ℝ) :
    n = m + 1 ∧
    isOrthonormalRows (fun t => rahtAC (T.left t) (T.right t)) ∧
    (∀ (i : Fin n) (d : Fin D),
      X i d - clusterMean X Finset.univ d =
        ∑ t : Fin m, rahtAC (T.left t) (T.right t) i *
          (∑ j : Fin n, rahtAC (T.left t) (T.right t) j * X j d)) ∧
    (∀ (k : ℕ) (err : Fin m → Fin D → ℝ) (i : Fin n) (d : Fin D),
      (clusterMean X Finset.univ d +
        ∑ t : Fin m, rahtAC (T.left t) (T.right t) i *
          ((∑ j : Fin n, rahtAC (T.left t) (T.right t) j * X j d) +
            if t.val < m - k then err t d else 0)) - X i d =
        raht1BitLeakage T.left T.right k err i d) ∧
    (∑ t : Fin m, rahtMergeEnergy T X t =
      ∑ i : Fin n, ∑ d : Fin D, (X i d - clusterMean X Finset.univ d) ^ 2) := by
  -- 1. n = m + 1
  have hn_eq : n = m + 1 := by
    obtain ⟨_, _, hcard⟩ := valid_tree_invariants T m (le_refl m)
    have hlast : (⟨m, Nat.lt_succ_of_le (le_refl m)⟩ : Fin (m + 1)) = Fin.last m := Fin.ext rfl
    rw [hlast, T.final_root, Finset.card_singleton] at hcard
    omega
  -- 2. Full m-row AC basis orthonormality
  have horth : isOrthonormalRows (fun t => rahtAC (T.left t) (T.right t)) := by
    intro r s
    by_cases hrs : r = s
    · subst hrs
      simp only [↓reduceIte]
      obtain ⟨hL, hR, hD, _⟩ := valid_tree_step_props T r
      have hnorm := (thm_5a_raht_ac_energy_and_support (D := 0) (T.left r) (T.right r)
        (fun _ => Fin.elim0) hL hR hD).1
      unfold vecSqNorm at hnorm
      unfold vecInner
      simpa only [sq] using hnorm
    · simp only [hrs, ↓reduceIte]
      have hinner_lt : ∀ t₁ t₂ : Fin m, t₁ < t₂ →
          vecInner (rahtAC (T.left t₁) (T.right t₁)) (rahtAC (T.left t₂) (T.right t₂)) = 0 := by
        intro t₁ t₂ hlt
        obtain ⟨hL₁, hR₁, hD₁, _⟩ := valid_tree_step_props T t₁
        obtain ⟨hL₂, hR₂, hD₂, _⟩ := valid_tree_step_props T t₂
        have hcast : t₂.castSucc = ⟨t₂.val, Nat.lt_succ_of_le (Nat.le_of_lt t₂.isLt)⟩ := Fin.ext rfl
        have hL₂_mem : T.left t₂ ∈ T.part ⟨t₂.val, Nat.lt_succ_of_le (Nat.le_of_lt t₂.isLt)⟩ := by
          rw [← hcast]; exact T.left_mem t₂
        have hR₂_mem : T.right t₂ ∈ T.part ⟨t₂.val, Nat.lt_succ_of_le (Nat.le_of_lt t₂.isLt)⟩ := by
          rw [← hcast]; exact T.right_mem t₂
        have hl1 := valid_tree_laminar T t₁ t₂.val (Nat.le_of_lt t₂.isLt) hlt (T.left t₂) hL₂_mem
        have hl2 := valid_tree_laminar T t₁ t₂.val (Nat.le_of_lt t₂.isLt) hlt (T.right t₂) hR₂_mem
        have hlaminar : Disjoint (T.left t₁ ∪ T.right t₁) (T.left t₂ ∪ T.right t₂) ∨
            T.left t₁ ∪ T.right t₁ ⊆ T.left t₂ ∨ T.left t₁ ∪ T.right t₁ ⊆ T.right t₂ := by
          rcases hl1 with hd1 | hs1
          · rcases hl2 with hd2 | hs2
            · exact Or.inl (Finset.disjoint_union_right.mpr ⟨hd1, hd2⟩)
            · exact Or.inr (Or.inr hs2)
          · exact Or.inr (Or.inl hs1)
        exact thm_5a_raht_ac_pairwise_orthogonal _ _ _ _ hL₁ hR₁ hD₁ hL₂ hR₂ hD₂ hlaminar
      rcases lt_or_gt_of_ne hrs with hlt | hgt
      · exact hinner_lt r s hlt
      · have hsym : vecInner (rahtAC (T.left r) (T.right r)) (rahtAC (T.left s) (T.right s)) =
            vecInner (rahtAC (T.left s) (T.right s)) (rahtAC (T.left r) (T.right r)) := by
          unfold vecInner; exact Finset.sum_congr rfl fun i _ => mul_comm _ _
        rw [hsym]; exact hinner_lt s r hgt
  -- 3. Exact centered RAHT synthesis
  have hsynth : ∀ (i : Fin n) (d : Fin D),
      X i d - clusterMean X Finset.univ d =
        ∑ t : Fin m, rahtAC (T.left t) (T.right t) i *
          (∑ j : Fin n, rahtAC (T.left t) (T.right t) j * X j d) := by
    intro i d
    set x : Fin n → ℝ := fun j => X j d
    set g : Fin (m + 1) → ℝ := fun s => ∑ C ∈ T.part s, dcProj C x i
    have hg0 : g 0 = x i := by
      dsimp only [g]
      rw [T.init_singletons, Finset.sum_image (fun a _ b _ h => Finset.singleton_injective h)]
      have hpt : ∀ j : Fin n, dcProj {j} x i = if i = j then x j else 0 := fun j => by
        unfold dcProj
        simp only [Finset.mem_singleton, Finset.sum_singleton, Finset.card_singleton, Nat.cast_one,
          div_one]
      simp_rw [hpt]
      simp
    have hglast : g (Fin.last m) = clusterMean X Finset.univ d := by
      dsimp only [g]
      rw [T.final_root, Finset.sum_singleton]
      unfold dcProj clusterMean
      simp [x]
    have hstep_g : ∀ t : Fin m,
        -(g t.succ - g t.castSucc) =
          rahtAC (T.left t) (T.right t) i * vecInner (rahtAC (T.left t) (T.right t)) x := by
      intro t
      obtain ⟨hL, hR, hD, hnot⟩ := valid_tree_step_props T t
      have hm := finset_sum_merge_step (T.part t.castSucc) (T.left t) (T.right t)
        (T.left_mem t) (T.right_mem t) (T.left_ne_right t) hnot (fun C => dcProj C x i)
      have hst := (raht_step_synthesis_and_sse (T.left t) (T.right t) x hL hR hD).1 i
      dsimp only [g]
      rw [T.step_update t]
      linarith
    have htel := fin_sum_telescope g
    calc X i d - clusterMean X Finset.univ d
        = -(g (Fin.last m) - g 0) := by rw [hg0, hglast]; dsimp only [x]; ring
      _ = -∑ t : Fin m, (g t.succ - g t.castSucc) := by rw [htel]
      _ = ∑ t : Fin m, -(g t.succ - g t.castSucc) := by rw [← Finset.sum_neg_distrib]
      _ = ∑ t : Fin m, rahtAC (T.left t) (T.right t) i *
            (∑ j : Fin n, rahtAC (T.left t) (T.right t) j * X j d) := by
          refine Finset.sum_congr rfl fun t _ => ?_
          rw [hstep_g t]; rfl
  -- 4. Exact 2-tier 1-bit reconstruction error = raht1BitLeakage
  have hrecon : ∀ (k : ℕ) (err : Fin m → Fin D → ℝ) (i : Fin n) (d : Fin D),
      (clusterMean X Finset.univ d +
        ∑ t : Fin m, rahtAC (T.left t) (T.right t) i *
          ((∑ j : Fin n, rahtAC (T.left t) (T.right t) j * X j d) +
            if t.val < m - k then err t d else 0)) - X i d =
        raht1BitLeakage T.left T.right k err i d := by
    intro k err i d
    have hsplit : ∑ t : Fin m, rahtAC (T.left t) (T.right t) i *
          ((∑ j : Fin n, rahtAC (T.left t) (T.right t) j * X j d) +
            if t.val < m - k then err t d else 0) =
        (∑ t : Fin m, rahtAC (T.left t) (T.right t) i *
          (∑ j : Fin n, rahtAC (T.left t) (T.right t) j * X j d)) +
        raht1BitLeakage T.left T.right k err i d := by
      unfold raht1BitLeakage
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun t _ => by split_ifs <;> ring
    rw [hsplit, ← hsynth i d]
    ring
  -- 5. Exact Parseval total energy conservation
  have hparseval : ∑ t : Fin m, rahtMergeEnergy T X t =
      ∑ i : Fin n, ∑ d : Fin D, (X i d - clusterMean X Finset.univ d) ^ 2 := by
    unfold rahtMergeEnergy
    rw [Finset.sum_comm]
    symm
    rw [Finset.sum_comm]
    symm
    refine Finset.sum_congr rfl fun d _ => ?_
    set x : Fin n → ℝ := fun j => X j d
    set h : Fin (m + 1) → ℝ := fun s => ∑ C ∈ T.part s, clusterSSE C x
    have hh0 : h 0 = 0 := by
      dsimp only [h]
      rw [T.init_singletons, Finset.sum_image (fun a _ b _ h => Finset.singleton_injective h)]
      refine Finset.sum_eq_zero fun j _ => ?_
      unfold clusterSSE
      simp
    have hhlast : h (Fin.last m) = ∑ i : Fin n, (X i d - clusterMean X Finset.univ d) ^ 2 := by
      dsimp only [h]
      rw [T.final_root, Finset.sum_singleton]
      unfold clusterSSE clusterMean
      rfl
    have hstep_h : ∀ t : Fin m,
        h t.succ - h t.castSucc = (∑ j : Fin n, rahtAC (T.left t) (T.right t) j * X j d) ^ 2 := by
      intro t
      obtain ⟨hL, hR, hD, hnot⟩ := valid_tree_step_props T t
      have hm := finset_sum_merge_step (T.part t.castSucc) (T.left t) (T.right t)
        (T.left_mem t) (T.right_mem t) (T.left_ne_right t) hnot (fun C => clusterSSE C x)
      have hst := (raht_step_synthesis_and_sse (T.left t) (T.right t) x hL hR hD).2
      dsimp only [h]
      rw [T.step_update t]
      have heq : vecInner (rahtAC (T.left t) (T.right t)) x =
          ∑ j : Fin n, rahtAC (T.left t) (T.right t) j * X j d := rfl
      rw [hm, hst, heq]
    have htel := fin_sum_telescope h
    calc ∑ t : Fin m, (∑ j : Fin n, rahtAC (T.left t) (T.right t) j * X j d) ^ 2
        = ∑ t : Fin m, (h t.succ - h t.castSucc) :=
          Finset.sum_congr rfl fun t _ => (hstep_h t).symm
      _ = h (Fin.last m) - h 0 := htel
      _ = ∑ i : Fin n, (X i d - clusterMean X Finset.univ d) ^ 2 := by rw [hh0, hhlast]; ring
  exact ⟨hn_eq, horth, hsynth, hrecon, hparseval⟩

theorem thm_5a_ward_raht_zero_preecho {n m D : ℕ}
    (left right : Fin m → Finset (Fin n))
    (hL : ∀ t : Fin m, (left t).Nonempty)
    (hR : ∀ t : Fin m, (right t).Nonempty)
    (hdisj : ∀ t : Fin m, Disjoint (left t) (right t))
    (E : Fin m → ℝ)
    (hmono : ∀ t₁ t₂ : Fin m, t₁ ≤ t₂ → E t₁ ≤ E t₂)
    (i : Fin n) (firstMerge : Fin m)
    (hfirst_mem : i ∈ left firstMerge ∪ right firstMerge)
    (hfirst_min : ∀ t : Fin m, i ∈ left t ∪ right t → firstMerge ≤ t)
    (k : ℕ) :
    ((∀ t : Fin m, t.val < m - k → rahtAC (left t) (right t) i = 0) ↔
      m - k ≤ firstMerge.val) ∧
    (m - k ≤ firstMerge.val →
      ∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
        raht1BitLeakage left right k err i d = 0) ∧
    (0 < D →
      ((∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
          raht1BitLeakage left right k err i d = 0) ↔
        m - k ≤ firstMerge.val)) ∧
    (∀ t_cut : Fin m, t_cut.val + 1 = m - k →
      E t_cut < E firstMerge →
      (∀ t : Fin m, i ∈ left t ∪ right t → m - k ≤ t.val ∧ E t_cut < E t) ∧
      (∀ t : Fin m, t.val < m - k → rahtAC (left t) (right t) i = 0) ∧
      (∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
        raht1BitLeakage left right k err i d = 0)) ∧
    (∀ t_cut : Fin m, t_cut.val + 1 = m - k →
      (∀ t : Fin m, m - k ≤ t.val → E t_cut < E t) →
      (E t_cut < E firstMerge ↔
        ∀ t : Fin m, t.val < m - k → rahtAC (left t) (right t) i = 0)) ∧
    (0 < D → ∀ t_cut : Fin m, t_cut.val + 1 = m - k →
      (∀ t : Fin m, m - k ≤ t.val → E t_cut < E t) →
      (E t_cut < E firstMerge ↔
        ∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
          raht1BitLeakage left right k err i d = 0)) := by
  have hsupp : ∀ t : Fin m, rahtAC (left t) (right t) i ≠ 0 ↔ i ∈ left t ∪ right t := fun t =>
    (thm_5a_raht_ac_energy_and_support (D := 0) (left t) (right t)
      (fun _ => Fin.elim0) (hL t) (hR t) (hdisj t)).2.2.2 i
  have hiff : (∀ t : Fin m, t.val < m - k → rahtAC (left t) (right t) i = 0) ↔
      m - k ≤ firstMerge.val := by
    constructor
    · intro hzero
      by_contra hlt
      push Not at hlt
      exact (hsupp firstMerge).mpr hfirst_mem (hzero firstMerge hlt)
    · intro hge t hlt
      by_contra hne
      have hle := hfirst_min t ((hsupp t).mp hne)
      exact Nat.not_lt_of_ge (le_trans hge hle) hlt
  have hleak : m - k ≤ firstMerge.val →
      ∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
        raht1BitLeakage left right k err i d = 0 := by
    intro hge err d
    unfold raht1BitLeakage
    refine Finset.sum_eq_zero fun t _ => ?_
    split_ifs with hlt
    · rw [hiff.mpr hge t hlt, zero_mul]
    · rfl
  have hleak_iff : 0 < D →
      ((∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
          raht1BitLeakage left right k err i d = 0) ↔
        m - k ≤ firstMerge.val) := by
    intro hD
    constructor
    · intro hall
      by_contra hlt
      push Not at hlt
      set err0 : Fin m → Fin D → ℝ := fun t _ => if t = firstMerge then 1 else 0
      set d0 : Fin D := ⟨0, hD⟩
      have hval := hall err0 d0
      have hcompute : raht1BitLeakage left right k err0 i d0 =
          rahtAC (left firstMerge) (right firstMerge) i := by
        unfold raht1BitLeakage
        have hpt : ∀ t : Fin m, (if t.val < m - k then rahtAC (left t) (right t) i * err0 t d0 else 0) =
            if t = firstMerge then rahtAC (left firstMerge) (right firstMerge) i else 0 := by
          intro t
          dsimp only [err0]
          by_cases htf : t = firstMerge
          · subst htf; simp [hlt]
          · simp [htf]
        simp_rw [hpt]
        simp
      rw [hcompute] at hval
      exact (hsupp firstMerge).mpr hfirst_mem hval
    · exact hleak
  have hthresh : ∀ t_cut : Fin m, t_cut.val + 1 = m - k →
      E t_cut < E firstMerge →
      (∀ t : Fin m, i ∈ left t ∪ right t → m - k ≤ t.val ∧ E t_cut < E t) ∧
      (∀ t : Fin m, t.val < m - k → rahtAC (left t) (right t) i = 0) ∧
      (∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
        raht1BitLeakage left right k err i d = 0) := by
    intro t_cut hcut hE
    have hgt : t_cut < firstMerge := by
      by_contra hle
      push Not at hle
      exact not_lt_of_ge (hmono firstMerge t_cut hle) hE
    have hge : m - k ≤ firstMerge.val := by
      have : t_cut.val < firstMerge.val := hgt
      omega
    refine ⟨fun t hmem => ?_, hiff.mpr hge, hleak hge⟩
    have hft : firstMerge ≤ t := hfirst_min t hmem
    exact ⟨le_trans hge hft, lt_of_lt_of_le hE (hmono firstMerge t hft)⟩
  have hnotie : ∀ t_cut : Fin m, t_cut.val + 1 = m - k →
      (∀ t : Fin m, m - k ≤ t.val → E t_cut < E t) →
      (E t_cut < E firstMerge ↔
        ∀ t : Fin m, t.val < m - k → rahtAC (left t) (right t) i = 0) := by
    intro t_cut hcut hstrict
    rw [hiff]
    constructor
    · intro hE
      have hgt : t_cut < firstMerge := by
        by_contra hle; push Not at hle
        exact not_lt_of_ge (hmono firstMerge t_cut hle) hE
      have : t_cut.val < firstMerge.val := hgt
      omega
    · intro hge
      exact hstrict firstMerge hge
  have hnotie_leak : 0 < D → ∀ t_cut : Fin m, t_cut.val + 1 = m - k →
      (∀ t : Fin m, m - k ≤ t.val → E t_cut < E t) →
      (E t_cut < E firstMerge ↔
        ∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
          raht1BitLeakage left right k err i d = 0) := by
    intro hD t_cut hcut hstrict
    rw [hleak_iff hD, ← hiff]
    exact hnotie t_cut hcut hstrict
  exact ⟨hiff, hleak, hleak_iff, hthresh, hnotie, hnotie_leak⟩

theorem thm_5a_clusterMean_union_and_greedy_ward_raht {n m D : ℕ}
    (T : ValidRAHTMergeTree n m) (X : Fin n → Fin D → ℝ)
    (hgreedy : IsGreedyWardTree T X) :
    (∀ (A B : Finset (Fin n)), A.Nonempty → B.Nonempty → Disjoint A B →
      clusterMean X (A ∪ B) =
        mergedMean (A.card : ℝ) (clusterMean X A) (B.card : ℝ) (clusterMean X B)) ∧
    (∀ t₁ t₂ : Fin m, t₁ ≤ t₂ → rahtMergeEnergy T X t₁ ≤ rahtMergeEnergy T X t₂) ∧
    (0 < m → 0 < D → ∀ (i : Fin n) (k : ℕ),
      ∃ firstMerge : Fin m,
        i ∈ T.left firstMerge ∪ T.right firstMerge ∧
        (∀ t : Fin m, i ∈ T.left t ∪ T.right t → firstMerge ≤ t) ∧
        ((∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
            raht1BitLeakage T.left T.right k err i d = 0) ↔
          m - k ≤ firstMerge.val) ∧
        (∀ t_cut : Fin m, t_cut.val + 1 = m - k →
          (∀ t : Fin m, m - k ≤ t.val → rahtMergeEnergy T X t_cut < rahtMergeEnergy T X t) →
          (rahtMergeEnergy T X t_cut < rahtMergeEnergy T X firstMerge ↔
            ∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
              raht1BitLeakage T.left T.right k err i d = 0))) := by
  -- 1. Centroid merge consistency: clusterMean X (A ∪ B) = mergedMean |A| μ_A |B| μ_B
  have hmean_union : ∀ (A B : Finset (Fin n)), A.Nonempty → B.Nonempty → Disjoint A B →
      clusterMean X (A ∪ B) =
        mergedMean (A.card : ℝ) (clusterMean X A) (B.card : ℝ) (clusterMean X B) := by
    intro A B hA hB hdisj
    funext d
    unfold clusterMean mergedMean
    have hA_ne : (A.card : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr hA.card_pos)
    have hB_ne : (B.card : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr hB.card_pos)
    have hAB_ne : (A.card : ℝ) + (B.card : ℝ) ≠ 0 :=
      ne_of_gt (add_pos (Nat.cast_pos.mpr hA.card_pos) (Nat.cast_pos.mpr hB.card_pos))
    rw [Finset.sum_union hdisj, Finset.card_union_of_disjoint hdisj, Nat.cast_add]
    field_simp [hA_ne, hB_ne, hAB_ne]
  -- 2. Actual RAHT merge energies equal Ward delta and are monotonically non-decreasing
  have henergy_eq : ∀ t : Fin m, rahtMergeEnergy T X t =
      wardDelta ((T.left t).card : ℝ) (clusterMean X (T.left t))
                ((T.right t).card : ℝ) (clusterMean X (T.right t)) := by
    intro t
    obtain ⟨hL, hR, hD, _⟩ := valid_tree_step_props T t
    exact (thm_5a_raht_ac_energy_and_support (T.left t) (T.right t) X hL hR hD).2.2.1
  have hadj : ∀ (j : ℕ) (hj : j + 1 < m),
      rahtMergeEnergy T X ⟨j, by omega⟩ ≤ rahtMergeEnergy T X ⟨j + 1, hj⟩ := by
    intro j hj
    set t₁ : Fin m := ⟨j, by omega⟩
    set t₂ : Fin m := ⟨j + 1, hj⟩
    rw [henergy_eq t₁, henergy_eq t₂]
    obtain ⟨hL₁, hR₁, hD₁, _⟩ := valid_tree_step_props T t₁
    have hsucc_eq : t₁.succ = t₂.castSucc := Fin.ext rfl
    have hA_mem : T.left t₂ ∈ insert (T.left t₁ ∪ T.right t₁)
        (((T.part t₁.castSucc).erase (T.left t₁)).erase (T.right t₁)) := by
      rw [← T.step_update t₁, hsucc_eq]; exact T.left_mem t₂
    have hB_mem : T.right t₂ ∈ insert (T.left t₁ ∪ T.right t₁)
        (((T.part t₁.castSucc).erase (T.left t₁)).erase (T.right t₁)) := by
      rw [← T.step_update t₁, hsucc_eq]; exact T.right_mem t₂
    have hmerge_le : ∀ C ∈ ((T.part t₁.castSucc).erase (T.left t₁)).erase (T.right t₁),
        wardDelta ((T.left t₁).card : ℝ) (clusterMean X (T.left t₁))
                  ((T.right t₁).card : ℝ) (clusterMean X (T.right t₁)) ≤
        wardDelta ((T.left t₁ ∪ T.right t₁).card : ℝ) (clusterMean X (T.left t₁ ∪ T.right t₁))
                  (C.card : ℝ) (clusterMean X C) := by
      intro C hC
      have hC1 := Finset.mem_erase.mp hC
      have hC2 := Finset.mem_erase.mp hC1.2
      obtain ⟨hne, _, _⟩ := valid_tree_invariants T t₁.val (Nat.le_of_lt t₁.isLt)
      have hcast : t₁.castSucc = ⟨t₁.val, Nat.lt_succ_of_le (Nat.le_of_lt t₁.isLt)⟩ := Fin.ext rfl
      have hC_ne : C.Nonempty := hne C (by rw [← hcast]; exact hC2.2)
      have hle1 := hgreedy t₁ (T.left t₁) C (T.left_mem t₁) hC2.2 hC2.1.symm
      have hle2 := hgreedy t₁ (T.right t₁) C (T.right_mem t₁) hC2.2 hC1.1.symm
      rw [Finset.card_union_of_disjoint hD₁, Nat.cast_add, hmean_union _ _ hL₁ hR₁ hD₁]
      exact (thm_5a_lance_williams_ward_monotone ((T.left t₁).card : ℝ) ((T.right t₁).card : ℝ)
        (C.card : ℝ) (clusterMean X (T.left t₁)) (clusterMean X (T.right t₁)) (clusterMean X C)
        (Nat.cast_pos.mpr hL₁.card_pos) (Nat.cast_pos.mpr hR₁.card_pos)
        (Nat.cast_pos.mpr hC_ne.card_pos)).2 hle1 hle2
    rcases Finset.mem_insert.mp hA_mem with hA_eq | hA_rem <;>
      rcases Finset.mem_insert.mp hB_mem with hB_eq | hB_rem
    · exact (T.left_ne_right t₂ (hA_eq.trans hB_eq.symm)).elim
    · rw [hA_eq]; exact hmerge_le (T.right t₂) hB_rem
    · rw [hB_eq]
      rw [wardDelta_symm ((T.left t₂).card : ℝ) (clusterMean X (T.left t₂))]
      exact hmerge_le (T.left t₂) hA_rem
    · have hA_in : T.left t₂ ∈ T.part t₁.castSucc :=
        (Finset.mem_erase.mp (Finset.mem_erase.mp hA_rem).2).2
      have hB_in : T.right t₂ ∈ T.part t₁.castSucc :=
        (Finset.mem_erase.mp (Finset.mem_erase.mp hB_rem).2).2
      exact hgreedy t₁ (T.left t₂) (T.right t₂) hA_in hB_in (T.left_ne_right t₂)
  have hmono : ∀ t₁ t₂ : Fin m, t₁ ≤ t₂ → rahtMergeEnergy T X t₁ ≤ rahtMergeEnergy T X t₂ := by
    intro t₁ t₂ hle
    obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le hle
    induction d generalizing t₂ with
    | zero =>
      have ht : t₁ = t₂ := Fin.ext (by omega)
      rw [ht]
    | succ d ih =>
      have ht2_lt : t₂.val < m := t₂.isLt
      have hprev_lt : t₁.val + d < m := by omega
      have hstep_le : rahtMergeEnergy T X ⟨t₁.val + d, hprev_lt⟩ ≤ rahtMergeEnergy T X t₂ := by
        have h2 := hadj (t₁.val + d) (by omega)
        have heq2 : (⟨t₁.val + d + 1, by omega⟩ : Fin m) = t₂ := Fin.ext (by dsimp only; omega)
        rw [heq2] at h2
        exact h2
      exact (ih ⟨t₁.val + d, hprev_lt⟩ (by change t₁.val ≤ t₁.val + d; omega) rfl).trans hstep_le
  -- 3. End-to-end leaf firstMerge construction + bidirectional 0-pre-echo equivalence
  have hbridge : 0 < m → 0 < D → ∀ (i : Fin n) (k : ℕ),
      ∃ firstMerge : Fin m,
        i ∈ T.left firstMerge ∪ T.right firstMerge ∧
        (∀ t : Fin m, i ∈ T.left t ∪ T.right t → firstMerge ≤ t) ∧
        ((∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
            raht1BitLeakage T.left T.right k err i d = 0) ↔
          m - k ≤ firstMerge.val) ∧
        (∀ t_cut : Fin m, t_cut.val + 1 = m - k →
          (∀ t : Fin m, m - k ≤ t.val → rahtMergeEnergy T X t_cut < rahtMergeEnergy T X t) →
          (rahtMergeEnergy T X t_cut < rahtMergeEnergy T X firstMerge ↔
            ∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
              raht1BitLeakage T.left T.right k err i d = 0)) := by
    intro hm hD i k
    have hn_eq : n = m + 1 := (thm_5a_raht_tree_orthonormal_parseval_synthesis T X).1
    set Si := Finset.univ.filter (fun t : Fin m => i ∈ T.left t ∪ T.right t)
    have hSi_ne : Si.Nonempty := by
      by_contra hempty
      rw [Finset.not_nonempty_iff_eq_empty] at hempty
      have hnot : ∀ t : Fin m, i ∉ T.left t ∪ T.right t := by
        intro t hmem
        have : t ∈ Si := Finset.mem_filter.mpr ⟨Finset.mem_univ t, hmem⟩
        rw [hempty] at this
        exact Finset.notMem_empty t this
      have hsing_persists : ∀ (s : ℕ) (hs : s ≤ m),
          ({i} : Finset (Fin n)) ∈ T.part ⟨s, Nat.lt_succ_of_le hs⟩ := by
        intro s
        induction s with
        | zero =>
          intro hs
          have h0 : (⟨0, Nat.lt_succ_of_le hs⟩ : Fin (m + 1)) = 0 := Fin.ext rfl
          rw [h0, T.init_singletons]
          exact Finset.mem_image_of_mem _ (Finset.mem_univ i)
        | succ s ih =>
          intro hs1
          set t : Fin m := ⟨s, hs1⟩
          have hcast : t.castSucc = ⟨s, Nat.lt_succ_of_le (Nat.le_of_succ_le hs1)⟩ := Fin.ext rfl
          have hsucc : t.succ = ⟨s + 1, Nat.lt_succ_of_le hs1⟩ := Fin.ext rfl
          rw [← hsucc, T.step_update t]
          refine Finset.mem_insert_of_mem (Finset.mem_erase.mpr ⟨?_, Finset.mem_erase.mpr ⟨?_, ?_⟩⟩)
          · intro hEq; apply hnot t; rw [← hEq]; exact Finset.mem_union_right _ (Finset.mem_singleton_self i)
          · intro hEq; apply hnot t; rw [← hEq]; exact Finset.mem_union_left _ (Finset.mem_singleton_self i)
          · rw [hcast]; exact ih (Nat.le_of_succ_le hs1)
      have hlast_mem := hsing_persists m (le_refl m)
      have hlast_eq : (⟨m, Nat.lt_succ_of_le (le_refl m)⟩ : Fin (m + 1)) = Fin.last m := Fin.ext rfl
      rw [hlast_eq, T.final_root, Finset.mem_singleton] at hlast_mem
      have hcard_eq : ({i} : Finset (Fin n)).card = (Finset.univ : Finset (Fin n)).card :=
        congrArg Finset.card hlast_mem
      rw [Finset.card_singleton, Finset.card_univ, Fintype.card_fin] at hcard_eq
      omega
    set fm := Si.min' hSi_ne
    have hfm_mem : i ∈ T.left fm ∪ T.right fm := (Finset.mem_filter.mp (Finset.min'_mem Si hSi_ne)).2
    have hfm_min : ∀ t : Fin m, i ∈ T.left t ∪ T.right t → fm ≤ t := fun t ht =>
      Finset.min'_le Si t (Finset.mem_filter.mpr ⟨Finset.mem_univ t, ht⟩)
    have hpe := thm_5a_ward_raht_zero_preecho (D := D) T.left T.right
      (fun t => (valid_tree_step_props T t).1)
      (fun t => (valid_tree_step_props T t).2.1)
      (fun t => (valid_tree_step_props T t).2.2.1)
      (rahtMergeEnergy T X) hmono i fm hfm_mem hfm_min k
    exact ⟨fm, hfm_mem, hfm_min, hpe.2.2.1 hD, hpe.2.2.2.2.2 hD⟩
  exact ⟨hmean_union, hmono, hbridge⟩

private lemma bessel_orthonormal {k n : ℕ} (Q : Fin k → Fin n → ℝ) (hQ : isOrthonormalRows Q)
    (x : Fin n → ℝ) :
    ∑ r : Fin k, (vecInner (Q r) x) ^ 2 ≤ vecSqNorm x := by
  set proj : Fin n → ℝ := fun c => ∑ r : Fin k, vecInner (Q r) x * Q r c
  have hnn : 0 ≤ vecSqNorm (fun c => x c - proj c) :=
    Finset.sum_nonneg fun c _ => sq_nonneg _
  have h1 : vecInner x proj = ∑ r : Fin k, (vecInner (Q r) x) ^ 2 := by
    unfold vecInner
    dsimp only [proj]
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun r _ => ?_
    have hrw : ∀ c : Fin n, x c * (vecInner (Q r) x * Q r c) =
        vecInner (Q r) x * (Q r c * x c) := fun c => by ring
    simp_rw [hrw, ← Finset.mul_sum]
    unfold vecInner; ring
  have h2 : vecSqNorm proj = ∑ r : Fin k, (vecInner (Q r) x) ^ 2 := by
    unfold vecSqNorm
    dsimp only [proj]
    have hexp : ∀ c : Fin n, (∑ r : Fin k, vecInner (Q r) x * Q r c) ^ 2 =
        ∑ r : Fin k, ∑ s : Fin k,
          (vecInner (Q r) x * vecInner (Q s) x) * (Q r c * Q s c) := by
      intro c
      rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun r _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun s _ => by ring
    simp_rw [hexp]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [Finset.sum_comm]
    have hinner : ∀ s : Fin k,
        ∑ c : Fin n, (vecInner (Q r) x * vecInner (Q s) x) * (Q r c * Q s c) =
        (vecInner (Q r) x * vecInner (Q s) x) * (if r = s then 1 else 0) := by
      intro s
      rw [← Finset.mul_sum]
      congr 1
      exact hQ r s
    simp_rw [hinner]
    simp [sq]
  have hdiff : vecSqNorm (fun c => x c - proj c) =
      vecSqNorm x - 2 * vecInner x proj + vecSqNorm proj := by
    unfold vecSqNorm vecInner
    have hrw : ∀ c : Fin n, (x c - proj c) ^ 2 =
        (x c) ^ 2 - 2 * (x c * proj c) + (proj c) ^ 2 := fun c => by ring
    simp_rw [hrw, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  linarith

theorem thm_5a_kyfan_max_principle {k m n : ℕ}
    (Q : Fin k → Fin n → ℝ) (v : Fin m → Fin n → ℝ) (lam : Fin m → ℝ)
    (hQ : isOrthonormalRows Q)
    (hv : isOrthonormalRows v)
    (hlam_nn : ∀ j : Fin m, 0 ≤ lam j)
    (hlam_anti : ∀ j₁ j₂ : Fin m, j₁ ≤ j₂ → lam j₂ ≤ lam j₁) :
    ∑ r : Fin k, spectralQuadForm lam v (Q r) ≤
      ∑ j : Fin m, if j.val < k then lam j else 0 := by
  set w : Fin m → ℝ := fun j => ∑ r : Fin k, (vecInner (Q r) (v j)) ^ 2
  have hlhs : ∑ r : Fin k, spectralQuadForm lam v (Q r) = ∑ j : Fin m, lam j * w j := by
    unfold spectralQuadForm
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp only [w]; rw [Finset.mul_sum]
  rw [hlhs]
  have hw_nn : ∀ j : Fin m, 0 ≤ w j := fun j =>
    Finset.sum_nonneg fun r _ => sq_nonneg _
  have hw_le1 : ∀ j : Fin m, w j ≤ 1 := fun j => by
    have hnorm : vecSqNorm (v j) = 1 := by
      have h := hv j j; simp [vecInner, vecSqNorm, sq] at h ⊢; exact h
    have hb := bessel_orthonormal Q hQ (v j)
    linarith
  have hw_sum : ∑ j : Fin m, w j ≤ (k : ℝ) := by
    dsimp only [w]
    rw [Finset.sum_comm]
    calc ∑ r : Fin k, ∑ j : Fin m, (vecInner (Q r) (v j)) ^ 2
        = ∑ r : Fin k, ∑ j : Fin m, (vecInner (v j) (Q r)) ^ 2 := by
          refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun j _ => ?_
          have hsym : vecInner (Q r) (v j) = vecInner (v j) (Q r) := by
            unfold vecInner; exact Finset.sum_congr rfl fun c _ => mul_comm _ _
          rw [hsym]
      _ ≤ ∑ r : Fin k, vecSqNorm (Q r) := Finset.sum_le_sum fun r _ => bessel_orthonormal v hv (Q r)
      _ = (k : ℝ) := by
          have h1 : ∀ r : Fin k, vecSqNorm (Q r) = 1 := fun r => by
            have h := hQ r r; simp [vecInner, vecSqNorm, sq] at h ⊢; exact h
          simp [h1]
  by_cases hk0 : k = 0
  · subst hk0
    have hzero : ∀ j : Fin m, w j = 0 := fun j => by simp [w]
    simp [hzero]
  · by_cases hkm : k ≤ m
    · set pivot : Fin m := ⟨k - 1, by omega⟩
      have hcard_top : (Finset.univ.filter (fun j : Fin m => j.val < k)).card = k := by
        have hbij : (Finset.univ.filter (fun j : Fin m => j.val < k)).card =
            (Finset.univ : Finset (Fin k)).card := by
          refine Finset.card_bij (fun (j : Fin m) (hj : j ∈ Finset.univ.filter (fun j : Fin m => j.val < k)) =>
            (⟨j.val, (Finset.mem_filter.mp hj).2⟩ : Fin k)) ?_ ?_ ?_
          · intro j _; exact Finset.mem_univ _
          · intro j₁ _ j₂ _ h; exact Fin.ext (Fin.mk.inj h)
          · intro r _; exact ⟨⟨r.val, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, r.isLt⟩, rfl⟩
        rw [hbij, Finset.card_univ, Fintype.card_fin]
      have hpt : ∀ j : Fin m,
          (if j.val < k then lam j else 0) - lam j * w j ≥
          lam pivot * ((if j.val < k then (1 : ℝ) else 0) - w j) := by
        intro j
        split_ifs with hlt
        · have hjle : j ≤ pivot := by change j.val ≤ k - 1; omega
          have hlam_ge : lam pivot ≤ lam j := hlam_anti j pivot hjle
          have h1w : 0 ≤ 1 - w j := by linarith [hw_le1 j]
          nlinarith
        · have hjge : pivot ≤ j := by change k - 1 ≤ j.val; omega
          have hlam_le : lam j ≤ lam pivot := hlam_anti pivot j hjge
          nlinarith [hw_nn j]
      have hsum := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => hpt j
      rw [Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib] at hsum
      have hone_sum : ∑ j : Fin m, (if j.val < k then (1 : ℝ) else 0) = (k : ℝ) := by
        rw [← Finset.sum_filter, Finset.sum_const, hcard_top, nsmul_eq_mul, mul_one]
      rw [hone_sum] at hsum
      have hnn : 0 ≤ lam pivot * ((k : ℝ) - ∑ j : Fin m, w j) :=
        mul_nonneg (hlam_nn pivot) (by linarith)
      linarith
    · push Not at hkm
      have hall : ∀ j : Fin m, j.val < k := fun j => lt_trans j.isLt hkm
      have hrw : ∀ j : Fin m, (if j.val < k then lam j else 0) = lam j := fun j =>
        ite_eq_left_iff.mpr fun h => (h (hall j)).elim
      simp_rw [hrw]
      exact Finset.sum_le_sum fun j _ => by nlinarith [hlam_nn j, hw_le1 j]

theorem thm_5a_entropy_kl_effective_rank_wall {m : ℕ}
    (p : Fin m → ℝ) (k : ℕ)
    (hp : isProbDist p)
    (hk1 : 1 ≤ k) (hkm : k < m) :
    shannonEntropyNat p ≤
      Real.log (m : ℝ) -
        binaryKL (∑ j : Fin m, if j.val < k then p j else 0) ((k : ℝ) / (m : ℝ)) ∧
    binaryKL (∑ j : Fin m, if j.val < k then p j else 0) ((k : ℝ) / (m : ℝ)) ≤
      Real.log ((m : ℝ) / effectiveRank p) := by
  set S_top := Finset.univ.filter (fun j : Fin m => j.val < k)
  set S_bot := Finset.univ.filter (fun j : Fin m => ¬ j.val < k)
  have hcard_top : S_top.card = k := by
    have hbij : S_top.card = (Finset.univ : Finset (Fin k)).card := by
      refine Finset.card_bij (fun (j : Fin m) (hj : j ∈ S_top) =>
        (⟨j.val, (Finset.mem_filter.mp hj).2⟩ : Fin k)) ?_ ?_ ?_
      · intro j _; exact Finset.mem_univ _
      · intro j₁ _ j₂ _ h; exact Fin.ext (Fin.mk.inj h)
      · intro r _; exact ⟨⟨r.val, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, r.isLt⟩, rfl⟩
    rw [hbij, Finset.card_univ, Fintype.card_fin]
  have hcard_bot : S_bot.card = m - k := by
    have hadd := Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin m))
      (fun j : Fin m => j.val < k) (fun _ => (1 : ℕ))
    simp only [Finset.sum_const, smul_eq_mul, mul_one, Finset.card_univ, Fintype.card_fin] at hadd
    dsimp only [S_top, S_bot] at hcard_top ⊢
    omega
  have htop_ne : S_top.Nonempty := Finset.card_pos.mp (by omega)
  have hbot_ne : S_bot.Nonempty := Finset.card_pos.mp (by omega)
  set a := ∑ j : Fin m, if j.val < k then p j else 0
  have ha_eq : ∑ j ∈ S_top, p j = a := by
    dsimp only [S_top, a]; rw [Finset.sum_filter]
  have h1a_eq : ∑ j ∈ S_bot, p j = 1 - a := by
    have hpart := Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin m))
      (fun j : Fin m => j.val < k) p
    rw [hp.2] at hpart
    dsimp only [S_top, S_bot] at ha_eq ⊢
    linarith
  have ha0 : 0 ≤ a := Finset.sum_nonneg fun j _ => by split_ifs; exact hp.1 j; exact le_refl 0
  have ha1 : a ≤ 1 := by
    have hnn : 0 ≤ ∑ j ∈ S_bot, p j := Finset.sum_nonneg fun j _ => hp.1 j
    linarith
  have hent_split : shannonEntropyNat p =
      (-(∑ j ∈ S_top, p j * Real.log (p j))) + (-(∑ j ∈ S_bot, p j * Real.log (p j))) := by
    unfold shannonEntropyNat
    have hpart := Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin m))
      (fun j : Fin m => j.val < k) (fun j => p j * Real.log (p j))
    dsimp only [S_top, S_bot]; linarith
  have hsc_top := scaled_entropy_le S_top p htop_ne (fun j _ => hp.1 j)
  have hsc_bot := scaled_entropy_le S_bot p hbot_ne (fun j _ => hp.1 j)
  rw [ha_eq, hcard_top] at hsc_top
  rw [h1a_eq, hcard_bot] at hsc_bot
  -- Exact algebraic identity: binaryKL a (k/m) = log m - (binaryEntropyNat a + a log k + (1-a) log (m-k))
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (by omega)
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (by omega)
  have hmk_pos : (0 : ℝ) < ((m - k : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
  have hmk_cast : ((m - k : ℕ) : ℝ) = (m : ℝ) - (k : ℝ) := Nat.cast_sub (le_of_lt hkm)
  have hq_pos : 0 < (k : ℝ) / (m : ℝ) := div_pos hk_pos hm_pos
  have h1q_eq : 1 - (k : ℝ) / (m : ℝ) = ((m - k : ℕ) : ℝ) / (m : ℝ) := by
    rw [hmk_cast]; field_simp [ne_of_gt hm_pos]
  have h1q_pos : 0 < 1 - (k : ℝ) / (m : ℝ) := by rw [h1q_eq]; exact div_pos hmk_pos hm_pos
  have hkl_id : binaryKL a ((k : ℝ) / (m : ℝ)) =
      Real.log (m : ℝ) - (-(a * Real.log a) + a * Real.log (k : ℝ) +
        (-((1 - a) * Real.log (1 - a)) + (1 - a) * Real.log ((m - k : ℕ) : ℝ))) := by
    unfold binaryKL
    have ht1 : a * Real.log (a / ((k : ℝ) / (m : ℝ))) =
        a * Real.log a - a * Real.log (k : ℝ) + a * Real.log (m : ℝ) := by
      rcases eq_or_lt_of_le ha0 with ha0' | ha_pos
      · rw [← ha0']; simp
      · rw [Real.log_div (ne_of_gt ha_pos) (ne_of_gt hq_pos),
            Real.log_div (ne_of_gt hk_pos) (ne_of_gt hm_pos)]; ring
    have ht2 : (1 - a) * Real.log ((1 - a) / (1 - (k : ℝ) / (m : ℝ))) =
        (1 - a) * Real.log (1 - a) - (1 - a) * Real.log ((m - k : ℕ) : ℝ) +
        (1 - a) * Real.log (m : ℝ) := by
      have h1a_nn : 0 ≤ 1 - a := by linarith
      rcases eq_or_lt_of_le h1a_nn with h1a0 | h1a_pos
      · rw [← h1a0]; simp
      · rw [h1q_eq, Real.log_div (ne_of_gt h1a_pos) (ne_of_gt (div_pos hmk_pos hm_pos)),
            Real.log_div (ne_of_gt hmk_pos) (ne_of_gt hm_pos)]; ring
    rw [ht1, ht2]; ring
  have h1 : shannonEntropyNat p ≤ Real.log (m : ℝ) - binaryKL a ((k : ℝ) / (m : ℝ)) := by
    linarith
  have h2 : binaryKL a ((k : ℝ) / (m : ℝ)) ≤ Real.log ((m : ℝ) / effectiveRank p) := by
    unfold effectiveRank
    rw [Real.log_div (ne_of_gt hm_pos) (ne_of_gt (Real.exp_pos _)), Real.log_exp]
    linarith
  exact ⟨h1, h2⟩

private lemma anti_topK_ge_avg {m : ℕ} (E : Fin m → ℝ) (k : ℕ)
    (hk1 : 1 ≤ k) (hkm : k < m)
    (hanti : ∀ r₁ r₂ : Fin m, r₁ ≤ r₂ → E r₂ ≤ E r₁)
    (hT_pos : 0 < ∑ r : Fin m, E r) :
    (k : ℝ) / (m : ℝ) ≤ topKEnergyFrac E k := by
  unfold topKEnergyFrac
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (by omega)
  rw [div_le_div_iff₀ hm_pos hT_pos]
  set pivot : Fin m := ⟨k - 1, by omega⟩
  set S_top := Finset.univ.filter (fun r : Fin m => r.val < k)
  set S_bot := Finset.univ.filter (fun r : Fin m => ¬ r.val < k)
  have hcard_top : S_top.card = k := by
    have hbij : S_top.card = (Finset.univ : Finset (Fin k)).card := by
      refine Finset.card_bij (fun (r : Fin m) (hr : r ∈ S_top) =>
        (⟨r.val, (Finset.mem_filter.mp hr).2⟩ : Fin k)) ?_ ?_ ?_
      · intro r _; exact Finset.mem_univ _
      · intro r₁ _ r₂ _ h; exact Fin.ext (Fin.mk.inj h)
      · intro j _; exact ⟨⟨j.val, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, j.isLt⟩, rfl⟩
    rw [hbij, Finset.card_univ, Fintype.card_fin]
  have hcard_bot : S_bot.card = m - k := by
    have hadd := Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin m))
      (fun r : Fin m => r.val < k) (fun _ => (1 : ℕ))
    simp only [Finset.sum_const, smul_eq_mul, mul_one, Finset.card_univ, Fintype.card_fin] at hadd
    dsimp only [S_top, S_bot] at hcard_top ⊢
    omega
  have htop_ge : (k : ℝ) * E pivot ≤ ∑ r ∈ S_top, E r := by
    calc (k : ℝ) * E pivot
        = ∑ _r ∈ S_top, E pivot := by rw [Finset.sum_const, hcard_top, nsmul_eq_mul]
      _ ≤ ∑ r ∈ S_top, E r := Finset.sum_le_sum fun r hr =>
          hanti r pivot (by change r.val ≤ k - 1; have := (Finset.mem_filter.mp hr).2; omega)
  have hbot_le : ∑ r ∈ S_bot, E r ≤ ((m - k : ℕ) : ℝ) * E pivot := by
    calc ∑ r ∈ S_bot, E r
        ≤ ∑ _r ∈ S_bot, E pivot := Finset.sum_le_sum fun r hr =>
          hanti pivot r (by change k - 1 ≤ r.val; have := (Finset.mem_filter.mp hr).2; omega)
      _ = ((m - k : ℕ) : ℝ) * E pivot := by rw [Finset.sum_const, hcard_bot, nsmul_eq_mul]
  have hpart : ∑ r ∈ S_top, E r + ∑ r ∈ S_bot, E r = ∑ r : Fin m, E r :=
    Finset.sum_filter_add_sum_filter_not _ _ _
  have htop_eq : ∑ r : Fin m, (if r.val < k then E r else 0) = ∑ r ∈ S_top, E r := by
    dsimp only [S_top]; rw [Finset.sum_filter]
  have hmk_cast : ((m - k : ℕ) : ℝ) = (m : ℝ) - (k : ℝ) := Nat.cast_sub (le_of_lt hkm)
  rw [hmk_cast] at hbot_le
  rw [htop_eq]
  have hmk_nn : 0 ≤ (m : ℝ) - (k : ℝ) := by rw [← hmk_cast]; exact Nat.cast_nonneg _
  have hk_nn : 0 ≤ (k : ℝ) := Nat.cast_nonneg _
  nlinarith

theorem thm_5a_orthogonal_kyfan_kl_wall {n k : ℕ}
    (Q : Fin (n - 1) → Fin n → ℝ)
    (v : Fin (n - 1) → Fin n → ℝ)
    (lam : Fin (n - 1) → ℝ)
    (hk1 : 1 ≤ k) (hkn : k < n - 1)
    (hQ : isOrthonormalRows Q)
    (hv : isOrthonormalRows v)
    (hlam_nn : ∀ j : Fin (n - 1), 0 ≤ lam j)
    (hlam_anti : ∀ j₁ j₂ : Fin (n - 1), j₁ ≤ j₂ → lam j₂ ≤ lam j₁)
    (hT_pos : 0 < ∑ j : Fin (n - 1), lam j)
    (hE_anti : ∀ r₁ r₂ : Fin (n - 1), r₁ ≤ r₂ →
      spectralQuadForm lam v (Q r₂) ≤ spectralQuadForm lam v (Q r₁))
    (hE_total : (∑ r : Fin (n - 1), spectralQuadForm lam v (Q r)) =
      ∑ j : Fin (n - 1), lam j) :
    ((k : ℝ) / ((n - 1 : ℕ) : ℝ)) ≤
      topKEnergyFrac (fun r => spectralQuadForm lam v (Q r)) k ∧
    topKEnergyFrac (fun r => spectralQuadForm lam v (Q r)) k ≤
      topKEnergyFrac lam k ∧
    topKEnergyFrac lam k ≤ 1 ∧
    binaryKL (topKEnergyFrac (fun r => spectralQuadForm lam v (Q r)) k)
        ((k : ℝ) / ((n - 1 : ℕ) : ℝ)) ≤
      binaryKL (topKEnergyFrac lam k) ((k : ℝ) / ((n - 1 : ℕ) : ℝ)) ∧
    binaryKL (topKEnergyFrac lam k) ((k : ℝ) / ((n - 1 : ℕ) : ℝ)) ≤
      Real.log (((n - 1 : ℕ) : ℝ) / effectiveRank (normalizeDist lam)) ∧
    (∀ f_crit : ℝ, ((k : ℝ) / ((n - 1 : ℕ) : ℝ)) ≤ f_crit → f_crit ≤ 1 →
      Real.exp (-binaryKL f_crit ((k : ℝ) / ((n - 1 : ℕ) : ℝ))) <
        effectiveRank (normalizeDist lam) / ((n - 1 : ℕ) : ℝ) →
      topKEnergyFrac (fun r => spectralQuadForm lam v (Q r)) k < f_crit) := by
  set E : Fin (n - 1) → ℝ := fun r => spectralQuadForm lam v (Q r)
  set q : ℝ := (k : ℝ) / ((n - 1 : ℕ) : ℝ)
  have hm_pos : (0 : ℝ) < ((n - 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
  have hq0 : 0 < q := div_pos (Nat.cast_pos.mpr (by omega)) hm_pos
  have hq1 : q < 1 := (div_lt_one hm_pos).mpr (Nat.cast_lt.mpr hkn)
  -- 1. q ≤ topKEnergyFrac E k
  have h1 : q ≤ topKEnergyFrac E k :=
    anti_topK_ge_avg E k hk1 hkn hE_anti (by rw [hE_total]; exact hT_pos)
  -- 2. topKEnergyFrac E k ≤ topKEnergyFrac lam k via Ky Fan
  have h2 : topKEnergyFrac E k ≤ topKEnergyFrac lam k := by
    unfold topKEnergyFrac
    rw [hE_total]
    apply div_le_div_of_nonneg_right _ (le_of_lt hT_pos)
    set Qtop : Fin k → Fin n → ℝ := fun r => Q ⟨r.val, lt_trans r.isLt hkn⟩
    have hQtop : isOrthonormalRows Qtop := fun r s => by
      dsimp only [Qtop]
      rw [hQ ⟨r.val, lt_trans r.isLt hkn⟩ ⟨s.val, lt_trans s.isLt hkn⟩]
      by_cases hrs : r = s
      · subst hrs; simp
      · have hne : (⟨r.val, lt_trans r.isLt hkn⟩ : Fin (n - 1)) ≠
            ⟨s.val, lt_trans s.isLt hkn⟩ := fun h => hrs (Fin.ext (Fin.mk.inj h))
        simp [hrs, hne]
    have hkf := thm_5a_kyfan_max_principle Qtop v lam hQtop hv hlam_nn hlam_anti
    have hsum_eq : ∑ r : Fin (n - 1), (if r.val < k then E r else 0) =
        ∑ r : Fin k, spectralQuadForm lam v (Qtop r) := by
      rw [← Finset.sum_filter]
      symm
      refine Finset.sum_bij (fun (r : Fin k) _ => (⟨r.val, lt_trans r.isLt hkn⟩ : Fin (n - 1)))
        ?_ ?_ ?_ ?_
      · intro r _; exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, r.isLt⟩
      · intro r₁ _ r₂ _ h; exact Fin.ext (Fin.mk.inj h)
      · intro j hj; exact ⟨⟨j.val, (Finset.mem_filter.mp hj).2⟩, Finset.mem_univ _, rfl⟩
      · intro r _; rfl
    rw [hsum_eq]; exact hkf
  -- 3. topKEnergyFrac lam k ≤ 1
  have h3 : topKEnergyFrac lam k ≤ 1 := by
    unfold topKEnergyFrac
    rw [div_le_one hT_pos]
    exact Finset.sum_le_sum fun j _ => by split_ifs; exact le_refl _; exact hlam_nn j
  -- 4. Monotonicity of binaryKL on [q, 1]
  have h4 : binaryKL (topKEnergyFrac E k) q ≤ binaryKL (topKEnergyFrac lam k) q :=
    binaryKL_mono_right hq0 hq1 h1 h2 h3
  -- 5. Entropy-KL effective-rank wall on p = normalizeDist lam
  have hp_prob : isProbDist (normalizeDist lam) := by
    refine ⟨fun j => div_nonneg (hlam_nn j) (le_of_lt hT_pos), ?_⟩
    unfold normalizeDist
    rw [← sum_div_eq, div_self (ne_of_gt hT_pos)]
  have htop_p : (∑ j : Fin (n - 1), if j.val < k then normalizeDist lam j else 0) =
      topKEnergyFrac lam k := by
    unfold topKEnergyFrac normalizeDist
    rw [sum_div_eq]
    refine Finset.sum_congr rfl fun j _ => by split_ifs <;> simp
  have h5 : binaryKL (topKEnergyFrac lam k) q ≤
      Real.log (((n - 1 : ℕ) : ℝ) / effectiveRank (normalizeDist lam)) := by
    have hw := (thm_5a_entropy_kl_effective_rank_wall (normalizeDist lam) k hp_prob hk1 hkn).2
    rw [htop_p] at hw
    exact hw
  -- 6. Barrier corollary
  have h6 : ∀ f_crit : ℝ, q ≤ f_crit → f_crit ≤ 1 →
      Real.exp (-binaryKL f_crit q) < effectiveRank (normalizeDist lam) / ((n - 1 : ℕ) : ℝ) →
      topKEnergyFrac E k < f_crit := by
    intro f_crit hqf hf1 hbar
    by_contra hge
    push Not at hge
    have hkl_le : binaryKL f_crit q ≤
        Real.log (((n - 1 : ℕ) : ℝ) / effectiveRank (normalizeDist lam)) :=
      (binaryKL_mono_right hq0 hq1 hqf hge (h2.trans h3)).trans (h4.trans h5)
    have hreff_pos : 0 < effectiveRank (normalizeDist lam) := Real.exp_pos _
    have hneg_ge : Real.log (effectiveRank (normalizeDist lam) / ((n - 1 : ℕ) : ℝ)) ≤
        -binaryKL f_crit q := by
      rw [Real.log_div (ne_of_gt hreff_pos) (ne_of_gt hm_pos)]
      rw [Real.log_div (ne_of_gt hm_pos) (ne_of_gt hreff_pos)] at hkl_le
      linarith
    have hexp_ge : effectiveRank (normalizeDist lam) / ((n - 1 : ℕ) : ℝ) ≤
        Real.exp (-binaryKL f_crit q) := by
      have h := Real.exp_le_exp.mpr hneg_ge
      rwa [Real.exp_log (div_pos hreff_pos hm_pos)] at h
    linarith
  exact ⟨h1, h2, h3, h4, h5, h6⟩

theorem thm_5a_two_tier_distortion_fcrit
    (c_hi c_bar c_lo f_k : ℝ)
    (hc1 : c_hi < c_bar) (hc2 : c_bar < c_lo) :
    (c_hi * f_k + c_lo * (1 - f_k) < c_bar ↔
      (c_lo - c_bar) / (c_lo - c_hi) < f_k) ∧
    (((4 : ℝ) ^ (-1 : ℤ) - (4 : ℝ) ^ (-2 : ℤ)) /
      ((4 : ℝ) ^ (-1 : ℤ) - (4 : ℝ) ^ (-4 : ℤ)) = (48 / 63 : ℝ)) := by
  have hden : 0 < c_lo - c_hi := by linarith
  refine ⟨?_, by norm_num⟩
  rw [div_lt_iff₀ hden]
  constructor <;> intro h <;> linarith
