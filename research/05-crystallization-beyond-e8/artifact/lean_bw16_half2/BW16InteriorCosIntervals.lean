import Mathlib.Data.Rat.Cast.Order
import Mathlib.Tactic

namespace BW16Half2.CosIntervals

/-- Coefficients in ascending degree order, evaluated by Horner's rule. -/
noncomputable def eval (z : ℝ) : List ℚ → ℝ
  | [] => 0
  | c :: q => c + z * eval z q

private def affine (a c : ℚ) : List ℚ → List ℚ
  | [] => [c]
  | h :: t => (c + a*h) :: affine a h t

private def shift (a : ℚ) : List ℚ → List ℚ
  | [] => []
  | c :: t => affine a c (shift a t)

private theorem eval_affine (a : ℚ) (z : ℝ) (p : List ℚ) (c : ℚ) :
    eval z (affine a c p) = c + ((a : ℝ)+z)*eval z p := by
  induction p generalizing c with
  | nil => simp [affine, eval]
  | cons h t ih => simp only [affine, eval, ih, Rat.cast_add, Rat.cast_mul]; ring

private theorem eval_shift (a : ℚ) (z : ℝ) (p : List ℚ) :
    eval z (shift a p) = eval ((a : ℝ)+z) p := by
  induction p with
  | nil => rfl
  | cons h t ih => simp only [shift, eval_affine, eval, ih]

/-- A rational lower bound on a polynomial throughout [0,w]. -/
private def lower (w : ℚ) : List ℚ → ℚ
  | [] => 0
  | c :: t => c + min 0 (w * lower w t)

private theorem lower_le (w : ℚ) (z : ℝ) (hz : 0 ≤ z) (hw : z ≤ w) (p : List ℚ) :
    (lower w p : ℝ) ≤ eval z p := by
  induction p with
  | nil => simp [lower, eval]
  | cons c t ih =>
    simp only [lower, eval, Rat.cast_add, Rat.cast_min, Rat.cast_zero, Rat.cast_mul]
    apply add_le_add le_rfl
    rcases le_total 0 (lower w t : ℝ) with h | h
    · exact (min_le_left _ _).trans (mul_nonneg hz (h.trans ih))
    · exact (min_le_right _ _).trans ((mul_le_mul_of_nonpos_right hw h).trans
        (mul_le_mul_of_nonneg_left ih hz))

private theorem cell_sound (p : List ℚ) (a b : ℚ) (z : ℝ) (ha : (a : ℝ) ≤ z) (hb : z ≤ b)
    (h : 0 ≤ lower (b-a) (shift a p)) : 0 ≤ eval z p := by
  have hw : z-(a:ℝ) ≤ (↑(b-a) : ℝ) := by push_cast; linarith
  have hh := lower_le (b-a) (z-a) (sub_nonneg.mpr ha) hw (shift a p)
  rw [eval_shift, show (a:ℝ)+(z-a) = z by ring] at hh
  exact (show (0:ℝ) ≤ (lower (b-a) (shift a p) : ℝ) by exact_mod_cast h).trans hh

/-- Test rational lower bounds, bisecting only intervals where they are inconclusive. -/
def check (p : List ℚ) (a b : ℚ) : ℕ → Bool
  | 0 => decide (0 ≤ lower (b-a) (shift a p))
  | n+1 => if 0 ≤ lower (b-a) (shift a p) then true
           else check p a ((a+b)/2) n && check p ((a+b)/2) b n

theorem sound (p : List ℚ) (a b : ℚ) (n : ℕ) (z : ℝ) (ha : (a : ℝ) ≤ z) (hb : z ≤ b)
    (h : check p a b n = true) : 0 ≤ eval z p := by
  induction n generalizing a b with
  | zero =>
    exact cell_sound p a b z ha hb (of_decide_eq_true h)
  | succ n ih =>
    simp only [check] at h
    split at h
    · exact cell_sound p a b z ha hb (by assumption)
    · simp only [Bool.and_eq_true] at h
      obtain ⟨hl,hr⟩ := h
      rcases le_total z (↑((a+b)/2) : ℝ) with hm | hm
      · exact ih a ((a+b)/2) ha hm hl
      · exact ih ((a+b)/2) b hm hb hr

end BW16Half2.CosIntervals
