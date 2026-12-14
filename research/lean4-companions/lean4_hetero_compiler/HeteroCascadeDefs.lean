import Init.Data.Rat

/-!
# HeteroCascadeDefs
Shared Pure-`Init` (`Init.Data.Rat` ONLY — ZERO Mathlib) definitions for `fs-yyqg` Cluster B:
  - Two-stage cascaded quantization Hessian-weighted MSE (`Q4_g64 -> xort2_g128` vs. `BF16 -> xort2_g128`),
    exact cross-term `2 ⟨Δ₄, Δ₂⟩_H`, PSD Cauchy–Schwarz envelope, and correlated-rounding negative control.
  - Two-layer `EvoPress` cross-Hessian interaction loss and sign-cancellation swap criterion.
  - Early-trunk → downstream router-flip sensitivity amplification (`fs-b06y` coupling).

ZERO Mathlib, ZERO `sorry`, ZERO `partial def`.
-/

namespace HeteroCompiler.Cascade

/-- Exact rational sum over `Fin n`. -/
def sumFin {n : Nat} (f : Fin n → Rat) : Rat :=
  match n with
  | 0 => 0
  | _ + 1 => f 0 + sumFin (fun i => f i.succ)

/-- Componentwise rational vector addition. -/
def vecAdd {d : Nat} (u v : Fin d → Rat) : Fin d → Rat :=
  fun i => u i + v i

/-- Scalar-vector multiplication. -/
def vecScale {d : Nat} (t : Rat) (u : Fin d → Rat) : Fin d → Rat :=
  fun i => t * u i

/-- Zero vector in `ℚ^d`. -/
def vecZero (d : Nat) : Fin d → Rat :=
  fun _ => 0

/-- Bilinear form `uᵀ M v = ∑_i ∑_j u_i M_{ij} v_j` over `ℚ^d₁ × ℚ^d₂`. -/
def bilinForm {d1 d2 : Nat} (M : Fin d1 → Fin d2 → Rat)
    (u : Fin d1 → Rat) (v : Fin d2 → Rat) : Rat :=
  sumFin (fun i => sumFin (fun j => u i * M i j * v j))

/-- Quadratic form `uᵀ H v` for a square matrix `H : Fin d → Fin d → Rat`. -/
def quadForm {d : Nat} (H : Fin d → Fin d → Rat)
    (u v : Fin d → Rat) : Rat :=
  bilinForm H u v

/-- Symmetry predicate for a rational square matrix. -/
def IsSymMat {d : Nat} (H : Fin d → Fin d → Rat) : Prop :=
  ∀ i j : Fin d, H i j = H j i

/-- Positive-semidefiniteness predicate for a rational square matrix. -/
def IsPSDMat {d : Nat} (H : Fin d → Fin d → Rat) : Prop :=
  ∀ v : Fin d → Rat, 0 ≤ quadForm H v v

/-- Two-layer coupled quadratic quantization loss (`EvoPress` / intra-block coupling):
    `L(Δ₁, Δ₂) = (1/2) Δ₁ᵀ H₁₁ Δ₁ + (1/2) Δ₂ᵀ H₂₂ Δ₂ + Δ₁ᵀ H₁₂ Δ₂`. -/
def twoLayerLoss {d1 d2 : Nat}
    (H11 : Fin d1 → Fin d1 → Rat)
    (H22 : Fin d2 → Fin d2 → Rat)
    (H12 : Fin d1 → Fin d2 → Rat)
    (d1v : Fin d1 → Rat) (d2v : Fin d2 → Rat) : Rat :=
  ((1 : Rat) / 2) * quadForm H11 d1v d1v +
  ((1 : Rat) / 2) * quadForm H22 d2v d2v +
  bilinForm H12 d1v d2v

/-- Downstream router-flip coupling sum `∑_{j > l} c_j` for layer `l : Fin L`. -/
def downstreamCouplingSum {L : Nat} (c : Fin L → Rat) (l : Fin L) : Rat :=
  sumFin (fun j : Fin L => if l.val < j.val then c j else 0)

/-- Effective marginal sensitivity of layer `l` combining isolated loss weight `w l`
    with downstream router-flip amplification `γ * ∑_{j > l} c_j`. -/
def effectiveTrunkSensitivity {L : Nat} (w c : Fin L → Rat) (γ : Rat) (l : Fin L) : Rat :=
  w l + γ * downstreamCouplingSum c l

end HeteroCompiler.Cascade
