import BW16Half2Defs
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

namespace BW16Half2

private theorem inner_sum (x y : Fin 16 → ℝ) :
    inner16R x y = ∑ i, x i * y i := by
  simp [inner16R, Fin.sum_univ_succ]
  ring

theorem interiorCS (k u : Fin 16 → ℝ) :
    (inner16R k u)^2 ≤ normSqR k * normSqR u := by
  simpa only [normSqR, inner_sum, ← sq] using
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ k u

theorem interior_norm_zero {x : Fin 16 → ℝ} (h : normSqR x = 0) : ∀ i, x i = 0 := by
  rw [normSqR, inner_sum] at h
  intro i
  have hle := Finset.single_le_sum (f := fun j => x j * x j)
      (fun j _ => mul_self_nonneg (x j)) (Finset.mem_univ i)
  nlinarith

end BW16Half2
