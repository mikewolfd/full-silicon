import BW16InteriorMomentDefs
import BW16InteriorPolyDefs
import BW16InteriorSum

namespace BW16Half2

theorem interior_shell_bound {s : List Vec16I} {n l : ℝ}
    (hm : InteriorShellMoments s n l) (cv ci a₂ a₄ b₂ b₄ b₆ : ℝ)
    (k u : Fin 16 → ℝ) (hc : 0 ≤ cv) (hi : 0 ≤ ci)
    (hlo : ∀ v ∈ s, let x := 2*Real.pi*dot16R v k;
                     a₂*x^2 - a₄*x^4 ≤ 1-Real.cos x)
    (hhi : ∀ v ∈ s, let x := 2*Real.pi*dot16R v k;
                     1-Real.cos x ≤ b₂*x^2 - b₄*x^4 + b₆*x^6) :
    interiorShellPoly n l cv ci a₂ a₄ b₂ b₄ b₆
        (normSqR k) (normSqR u) ((inner16R k u)^2) ≤ shellBlochQuad s cv ci k u := by
  have h := interior_weighted_shell s cv ci a₂ a₄ b₂ b₄ b₆ k u hc hi hlo hhi
  rw [hm.m22, hm.m42, hm.m2, hm.m4, hm.m6] at h
  unfold interiorShellPoly
  linarith only [h]

end BW16Half2
