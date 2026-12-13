import BW16InteriorGeometry

namespace BW16Half2

/-- A non-lattice wavevector strictly inside the ball, and a nonzero direction. -/
theorem bw16_interior_domain_witness :
    ∃ k u : Fin 16 → ℝ, ¬ InBW16Dual k ∧ 0 < normSqR k ∧
        normSqR k < ((47 : ℝ)/100)^2 ∧ 0 < normSqR u := by
  refine ⟨fun _ => 1/16, fun _ => 1, ?_, ?_, ?_, ?_⟩
  · rintro ⟨p, _, hp⟩
    have h := hp 0
    have h₁ : ((phiVec16 p).get 0 : ℝ) = 1/4 := by linarith
    have hr : (0:ℝ) < ((phiVec16 p).get 0 : ℝ) := by linarith
    have hpos : (0 : ℤ) < (phiVec16 p).get 0 := by exact_mod_cast hr
    have hr' : ((phiVec16 p).get 0 : ℝ) < 1 := by linarith
    have hlt : (phiVec16 p).get 0 < (1 : ℤ) := by exact_mod_cast hr'
    omega
  all_goals norm_num [normSqR, inner16R]

end BW16Half2
