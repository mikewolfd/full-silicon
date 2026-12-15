import Init.Data.Rat

/-!
# ExactPrelude.RatCore
Shared Pure-`Init` rational algebra, absolute value, powers, and quadratic-vertex minimization
for all Wave-3 Lean 4 suites (zero Mathlib, zero `sorry`, zero `native_decide`).
-/

namespace ExactPrelude

/-- Rational absolute value. -/
def rabs (x : Rat) : Rat := if 0 ≤ x then x else -x

theorem rabs_nonneg (x : Rat) : 0 ≤ rabs x := by
  unfold rabs; split <;> grind

theorem rabs_neg (x : Rat) : rabs (-x) = rabs x := by
  unfold rabs; split <;> split <;> grind

theorem rabs_sq (x : Rat) : rabs x * rabs x = x * x := by
  unfold rabs; split <;> grind

theorem sq_nonneg (x : Rat) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Rat.mul_nonneg h h
  · have h' : 0 ≤ -x := by grind
    have hmul : 0 ≤ (-x) * (-x) := Rat.mul_nonneg h' h'
    grind

theorem sq_pos_of_ne_zero {x : Rat} (hx : x ≠ 0) : 0 < x * x := by
  by_cases h : 0 < x
  · exact Rat.mul_pos h h
  · have h' : 0 < -x := by grind
    have hmul : 0 < (-x) * (-x) := Rat.mul_pos h' h'
    grind

theorem add_sq_nonneg (x y : Rat) : 0 ≤ x * x + y * y := by
  have hx := sq_nonneg x
  have hy := sq_nonneg y
  grind

/-- Exact rational natural-number power. -/
def rpow (x : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => x * rpow x n

theorem rpow_zero (x : Rat) : rpow x 0 = 1 := rfl
theorem rpow_succ (x : Rat) (n : Nat) : rpow x (n + 1) = x * rpow x n := rfl

theorem rpow_nonneg {x : Rat} (hx : 0 ≤ x) : ∀ n, 0 ≤ rpow x n
  | 0 => by simp [rpow]; decide
  | n + 1 => Rat.mul_nonneg hx (rpow_nonneg hx n)

theorem rpow_pos {x : Rat} (hx : 0 < x) : ∀ n, 0 < rpow x n
  | 0 => by simp [rpow]; decide
  | n + 1 => Rat.mul_pos hx (rpow_pos hx n)

theorem rpow_mul_distrib (x y : Rat) : ∀ n, rpow (x * y) n = rpow x n * rpow y n
  | 0 => by simp [rpow]
  | n + 1 => by
      simp only [rpow, rpow_mul_distrib x y n]
      grind

theorem rpow_strict_mono_base {x y : Rat} (hx : 0 ≤ x) (hxy : x < y) :
    ∀ {n : Nat}, 0 < n → rpow x n < rpow y n
  | 0, h => absurd h (Nat.lt_irrefl 0)
  | 1, _ => by simp [rpow]; exact hxy
  | n + 2, _ => by
      have ih := rpow_strict_mono_base hx hxy (Nat.succ_pos n)
      have hy : 0 < y := by grind
      have hxn : 0 ≤ rpow x (n + 1) := rpow_nonneg hx (n + 1)
      have h1 : x * rpow x (n + 1) ≤ y * rpow x (n + 1) := by
        have hdiff : 0 ≤ (y - x) * rpow x (n + 1) := Rat.mul_nonneg (by grind) hxn
        grind
      have h2 : y * rpow x (n + 1) < y * rpow y (n + 1) := by
        have hdiff : 0 < y * (rpow y (n + 1) - rpow x (n + 1)) := Rat.mul_pos hy (by grind)
        grind
      change x * rpow x (n + 1) < y * rpow y (n + 1)
      grind

theorem rat_mul_div_cancel {a b : Rat} (ha : a ≠ 0) : a * (b / a) = b := by
  rw [Rat.mul_comm, Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel a ha, Rat.mul_one]

/-- Exact completion-of-square identity for any nondegenerate quadratic `a * t^2 - 2 * b * t + c` (`a ≠ 0`). -/
theorem quad_vertex_identity (a b c t : Rat) (ha : a ≠ 0) :
    a * (t * t) - 2 * b * t + c =
      a * ((t - b / a) * (t - b / a)) + (c - (b * b) / a) := by
  have h1 : a * (b / a) = b := rat_mul_div_cancel ha
  have h2 : a * ((b / a) * (b / a)) = (b * b) / a := by
    calc a * ((b / a) * (b / a))
        = (a * (b / a)) * (b / a) := by grind
      _ = b * (b / a) := by rw [h1]
      _ = (b * b) / a := by rw [Rat.div_def, Rat.div_def, Rat.mul_assoc]
  calc a * (t * t) - 2 * b * t + c
      = a * (t * t) - 2 * (a * (b / a)) * t + a * ((b / a) * (b / a)) + (c - (b * b) / a) := by
          rw [h1, h2]; grind
    _ = a * ((t - b / a) * (t - b / a)) + (c - (b * b) / a) := by grind

theorem quad_vertex_min (a b c t : Rat) (ha : 0 < a) :
    c - (b * b) / a ≤ a * (t * t) - 2 * b * t + c := by
  have hne : a ≠ 0 := by grind
  rw [quad_vertex_identity a b c t hne]
  have hsq : 0 ≤ a * ((t - b / a) * (t - b / a)) :=
    Rat.mul_nonneg (by grind) (sq_nonneg (t - b / a))
  grind

theorem quad_vertex_attained (a b c : Rat) (ha : a ≠ 0) :
    a * ((b / a) * (b / a)) - 2 * b * (b / a) + c = c - (b * b) / a := by
  rw [quad_vertex_identity a b c (b / a) ha]
  grind

/-- Exact rational AM-GM: `2 * x * y ≤ x^2 + y^2`. -/
theorem two_mul_le_sq_add_sq (x y : Rat) : 2 * x * y ≤ x * x + y * y := by
  have h := sq_nonneg (x - y)
  grind

end ExactPrelude
