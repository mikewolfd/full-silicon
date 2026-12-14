import BW16InteriorGeometry

namespace BW16Half2

/-- Join a punctured ball about zero and the certified exterior, translating the
ball argument only when the wavevector is strictly closer than the cutoff. -/
theorem interior_exterior_join
    (Q : (Fin 16 → ℝ) → (Fin 16 → ℝ) → ℝ)
    (per : ∀ k u y, InBW16Dual y → Q (fun i => k i + y i) u = Q k u)
    (ext : ∀ k u, (∀ y, InBW16Dual y → ((47 : ℝ)/100)^2 ≤ normSqR (fun i => k i - y i)) →
      0 < normSqR u → 0 < Q k u)
    (ball : ∀ k u : Fin 16 → ℝ, 0 < normSqR k → normSqR k ≤ ((47 : ℝ)/100)^2 →
      0 < normSqR u → 0 < Q k u)
    (k u : Fin 16 → ℝ) (hk : ¬ InBW16Dual k) (hu : 0 < normSqR u) :
    0 < Q k u := by
  classical
  by_cases he : ∀ y : Fin 16 → ℝ, InBW16Dual y →
      ((47 : ℝ)/100)^2 ≤ normSqR (fun i => k i - y i)
  · exact ext k u he hu
  push Not at he
  obtain ⟨y, hy, hdist⟩ := he
  let δ : Fin 16 → ℝ := fun i => k i - y i
  have hδ : 0 < normSqR δ := by
    apply lt_of_le_of_ne (normSqR_nonneg δ)
    intro hz
    have heq : k = y := funext (fun i => sub_eq_zero.mp (interior_norm_zero hz.symm i))
    exact hk (heq ▸ hy)
  have hdecomp : (fun i => δ i + y i) = k := by
    funext i
    exact sub_add_cancel _ _
  have hper := per δ u y hy
  rw [hdecomp] at hper
  rw [hper]
  exact ball δ u hδ hdist.le hu

end BW16Half2
