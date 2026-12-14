import BW16InteriorDesign
import BW16InteriorReduction

namespace BW16Half2

attribute [local irreducible] blochHessianQuad bw16R8Half bw16R12Half
set_option maxRecDepth 8192

theorem bw16_interior_coercive (k u : Fin 16 → ℝ)
    (hk : 0 < normSqR k) (hr : normSqR k ≤ ((47 : ℝ) / 100)^2)
    (hu : 0 < normSqR u) :
    61.689747281677 * (normSqR k * normSqR u) ≤ blochHessianQuad bw16R8Half bw16R12Half k u :=
  interior_coercive_of_moments interiorMoments8 interiorMoments12 k u hk hr hu

private theorem positive_from_bound (q t n : ℝ) (ht : 0 < t) (hn : 0 < n)
    (hl : 61.689747281677 * (t*n) ≤ q) : 0 < q :=
  lt_of_lt_of_le (mul_pos (by norm_num : (0 : ℝ) < 61.689747281677) (mul_pos ht hn)) hl

theorem bw16_interior_pos (k u : Fin 16 → ℝ)
    (hk : 0 < normSqR k) (hr : normSqR k ≤ ((47 : ℝ) / 100)^2)
    (hu : 0 < normSqR u) :
    0 < blochHessianQuad bw16R8Half bw16R12Half k u := by
  generalize hq : blochHessianQuad bw16R8Half bw16R12Half k u = q
  have hl := bw16_interior_coercive k u hk hr hu
  rw [hq] at hl
  exact positive_from_bound q (normSqR k) (normSqR u) hk hu hl

end BW16Half2
