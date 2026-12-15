import BW16Half2Defs

namespace BW16Half2

/-- Contribution of a half-shell of size `n` and squared radius `l` after
applying the lower and upper cosine polynomials and the spherical moments.
Here `t = ‖k‖²`, `q = ‖u‖²` and `z = ⟪k,u⟫²`. -/
noncomputable def interiorShellPoly (n l cv ci a2 a4 b2 b4 b6 t q z : ℝ) : ℝ :=
  cv * (a2 * (2 * Real.pi)^2 * (n*l^2/288) * (t*q + 2*z)
      - a4 * (2 * Real.pi)^4 * (3*n*l^3/5760) * (t^2*q + 4*t*z))
    - ci * q * (b2 * (2 * Real.pi)^2 * (n*l/16) * t
      - b4 * (2 * Real.pi)^4 * (3*n*l^2/288) * t^2
      + b6 * (2 * Real.pi)^6 * (15*n*l^3/5760) * t^3)

end BW16Half2
