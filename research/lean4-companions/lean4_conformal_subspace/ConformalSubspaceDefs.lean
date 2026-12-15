module

public import Mathlib.Algebra.Order.Star.Real
public import Mathlib.LinearAlgebra.Matrix.PosDef
public import Mathlib.Analysis.Matrix.LDL
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.LinearAlgebra.Matrix.ToLin
public import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.Complex.ExponentialBounds

@[expose] public section

/-!
# ConformalSubspaceDefs
Self-contained Mathlib v4.36.0 definitions (zero `MeasureTheory`, zero `Spectrum`) for
`research/lean4-companions/lean4_conformal_subspace/` (`fs-zoyx`), covering five production
theorem families with zero overlap against Paper 8, `QuantGeometry`, `ServingControl`,
and `ConeDeflation`:

1. Online & `B > 8` Batched Conformal PID / DtACI Stability (`croq.py`);
2. Hunter–Lange MM Monotonicity & Group-Conditional Fixed-Point Invariants for
   `BatchGCP` / `BatchMVP` (`croq.py`, `fewshot_router.py`);
3. `P_perp` Subspace-Escape Failure Boundary & `L`-Layer RMS-Clamp Universal Envelope
   (`subspace_adapter.py`, complementing `QuantGeometryMatrixSpec.thm_u6_3_proud_woodbury_anchor_drift`);
4. Canonical Thin-QR `Q_512` Isometry / MRL Non-Commutativity & Modality-Split
   Law of Total Covariance + `Defl240` Exact `iff` Threshold (`_qr_subspace.py`, `fs-vpsl`);
5. Rank-Deficient Empirical Hessian `N < K` Nullspace Optimism (`fs-3lq8`, `fs-u0nb`).
-/

open scoped BigOperators Matrix

namespace ConformalSubspace

/-! ### Shared Euclidean & Matrix Primitives -/

/-- Squared Euclidean norm `‖x‖₂² = ∑_i x_i²` on `Fin d → ℝ`. -/
def vecNormSq {d : ℕ} (x : Fin d → ℝ) : ℝ :=
  dotProduct x x

/-- Euclidean norm `‖x‖₂ = √(∑_i x_i²)` on `Fin d → ℝ`. -/
noncomputable def vecNorm {d : ℕ} (x : Fin d → ℝ) : ℝ :=
  Real.sqrt (vecNormSq x)

/-- Squared Frobenius norm `‖A‖_F² = ∑_{i,j} A_{ij}²` on `Matrix m n ℝ`. -/
def matFrobSq {m n : Type*} [Fintype m] [Fintype n] (A : Matrix m n ℝ) : ℝ :=
  ∑ i : m, ∑ j : n, (A i j) ^ 2

/-- Upper-triangular predicate on `Matrix (Fin n) (Fin n) ℝ`: zero strictly below diagonal. -/
def IsUpperTri {n : ℕ} (R : Matrix (Fin n) (Fin n) ℝ) : Prop :=
  ∀ i j : Fin n, j < i → R i j = 0

/-- Operator-norm upper bound `‖A v‖₂ ≤ M ‖v‖₂` for all `v : Fin d → ℝ`. -/
def HasOpNormLe {m d : ℕ} (A : Matrix (Fin m) (Fin d) ℝ) (M : ℝ) : Prop :=
  ∀ v : Fin d → ℝ, vecNorm (A *ᵥ v) ≤ M * vecNorm v

/-- Matrix Loewner lower bound `H ⪰ λ_min I_K` in quadratic-form sense. -/
def LoewnerGeScalar {K : ℕ} (H : Matrix (Fin K) (Fin K) ℝ) (lamMin : ℝ) : Prop :=
  ∀ v : Fin K → ℝ, lamMin * vecNormSq v ≤ dotProduct v (H *ᵥ v)

/-! ### Family 1: Online & Batched Conformal PID / Vanilla ACI / DtACI (`croq.py`) -/

/-- Conformal PID saturation horizon `h(x) = c_sat * x / log (x + 1)` (`croq.py:1227`). -/
noncomputable def pidHorizon (cSat x : ℝ) : ℝ :=
  cSat * x / Real.log (x + 1)

/-- Smooth saturating-`tan` Conformal PID integrator term `u_I(r) = K_i * α * tan(π/2 * r)`. -/
noncomputable def pidTanTerm (kI α r : ℝ) : ℝ :=
  kI * α * Real.tan (Real.pi / 2 * r)

/-- Exact smooth upper `tan`-crossing threshold `r_+* = (2 / π) * arctan((1 + K_d) / K_i)`
    at which `α - u_I(r) - u_D ≤ 0` for all `|u_D| ≤ K_d * α`. -/
noncomputable def pidSmoothUpperThresh (kI kD : ℝ) : ℝ :=
  (2 / Real.pi) * Real.arctan ((1 + kD) / kI)

/-- Exact smooth lower `tan`-crossing threshold `r_-* = (2 / π) * arctan((1 - α + K_d * α) / (K_i * α))`
    at which `α - u_I(r) - u_D ≥ 1` for all `|u_D| ≤ K_d * α`. -/
noncomputable def pidSmoothLowerThresh (kI kD α : ℝ) : ℝ :=
  (2 / Real.pi) * Real.arctan ((1 - α + kD * α) / (kI * α))

/-- Cumulative miscoverage excess `E_m = ∑_{j < m} (∑_{i : Fin B} e_{j,i} - B * α)`
    over `m` simultaneous batches of size `B`. -/
def batchExcess {B : ℕ} (α : ℝ) (e : ℕ → Fin B → ℝ) : ℕ → ℝ
  | 0 => 0
  | m + 1 => batchExcess α e m + ((∑ i : Fin B, e m i) - (B : ℝ) * α)

/-- Single-batch initial PID integrator ratio `r_1(B, t0, δ) = (B * δ) / h(c_sat, B + t0)`
    under a Batch-1 miscoverage excess `δ` per item. -/
noncomputable def batchOneRatio (cSat B t0 δ : ℝ) : ℝ :=
  (B * δ) / pidHorizon cSat (B + t0)

/-- Guarded `croq.py` `pid_t0` horizon `max(t0_cfg, max(40, 2 * B))` for `B > 1`. -/
def guardedPidT0 (t0Cfg : ℝ) (B : ℕ) : ℝ :=
  max t0Cfg (max 40 (2 * (B : ℝ)))

/-- Real-valued miscoverage indicator `1[s > q]`. -/
noncomputable def missInd (s q : ℝ) : ℝ :=
  if q < s then 1 else 0

/-- Batched Vanilla ACI level recursion `α_{m+1} = α_m + γ * ∑_i (α - e_{m,i})` (`croq.py:1395`). -/
def batchAciLevel {B : ℕ} (α γ α0 : ℝ) (e : ℕ → Fin B → ℝ) : ℕ → ℝ
  | 0 => α0
  | m + 1 => batchAciLevel α γ α0 e m + γ * ∑ i : Fin B, (α - e m i)

/-- `τ`-delayed scalar ACI level recursion `α_{t+1} = α_t + γ * (α - e_{t - τ})` for `t ≥ τ`
    (with pre-delay steps using `α` so `α_t = α_0` for `t ≤ τ`, modeling zero feedback before `τ`). -/
def delayedAciLevel (τ : ℕ) (α γ α0 : ℝ) (e : ℕ → ℝ) : ℕ → ℝ
  | 0 => α0
  | t + 1 =>
      if τ ≤ t then
        delayedAciLevel τ α γ α0 e t + γ * (α - e (t - τ))
      else
        delayedAciLevel τ α γ α0 e t

/-- Exact pinball loss `ρ_τ(r) = τ * r` if `r ≥ 0` else `(τ - 1) * r` (`croq.py:656, 1520`). -/
noncomputable def pinballLoss (τ r : ℝ) : ℝ :=
  if 0 ≤ r then τ * r else (τ - 1) * r

/-- DtACI Fixed-Share Hedge weight update (`croq.py:1305-1315`). -/
noncomputable def dtaciFixedShare {K : ℕ} (w ℓ : Fin K → ℝ) (η σ c : ℝ) (k : Fin K) : ℝ :=
  let unnorm : Fin K → ℝ := fun j => w j * Real.exp (-η * (ℓ j - c))
  let Z : ℝ := ∑ j : Fin K, unnorm j
  (1 - σ) * (unnorm k / Z) + σ / (K : ℝ)

/-! ### Family 2: Hunter–Lange MM & `BatchGCP` / `BatchMVP` (`croq.py`, `fewshot_router.py`) -/

/-- `ε`-smoothed Huber absolute value `φ_ε(r) = r²/(2ε) + ε/2` for `|r| ≤ ε`, else `|r|`. -/
noncomputable def huberAbs (ε r : ℝ) : ℝ :=
  if |r| ≤ ε then r ^ 2 / (2 * ε) + ε / 2 else |r|

/-- Derivative `φ'_ε(r) = r / max(|r|, ε)` of `huberAbs`. -/
noncomputable def huberAbsDeriv (ε r : ℝ) : ℝ :=
  r / max |r| ε

/-- Hunter–Lange quadratic majorizer `Q_ε(r | r0) = φ_ε(r0) + (r² - r0²) / (2 max(|r0|, ε))`. -/
noncomputable def huberQuadMaj (ε r0 r : ℝ) : ℝ :=
  huberAbs ε r0 + (r ^ 2 - r0 ^ 2) / (2 * max |r0| ε)

/-- `ε`-smoothed pinball loss `ρ_{τ,ε}(r) = (1/2) φ_ε(r) + (τ - 1/2) r`. -/
noncomputable def smoothPinball (τ ε r : ℝ) : ℝ :=
  (1 / 2 : ℝ) * huberAbs ε r + (τ - 1 / 2) * r

/-- Exact unsmoothed L2-regularized pinball objective `F_0(θ)`. -/
noncomputable def exactRegPinballObj {n d : ℕ} (Φ : Matrix (Fin n) (Fin d) ℝ) (y : Fin n → ℝ)
    (lam : Fin d → ℝ) (τ : ℝ) (θ : Fin d → ℝ) : ℝ :=
  (∑ i : Fin n, pinballLoss τ (y i - (Φ *ᵥ θ) i)) +
    (1 / 2 : ℝ) * ∑ j : Fin d, lam j * (θ j) ^ 2

/-- Smoothed L2-regularized Hunter–Lange objective `F_ε(θ)`. -/
noncomputable def smoothRegPinballObj {n d : ℕ} (Φ : Matrix (Fin n) (Fin d) ℝ) (y : Fin n → ℝ)
    (lam : Fin d → ℝ) (τ ε : ℝ) (θ : Fin d → ℝ) : ℝ :=
  (∑ i : Fin n, smoothPinball τ ε (y i - (Φ *ᵥ θ) i)) +
    (1 / 2 : ℝ) * ∑ j : Fin d, lam j * (θ j) ^ 2

/-- Hunter–Lange MM weights `a_i(θ) = 1 / (2 max(|y_i - (Φ θ)_i|, ε))` (`croq.py:1576`). -/
noncomputable def mmWeights {n d : ℕ} (Φ : Matrix (Fin n) (Fin d) ℝ) (y : Fin n → ℝ)
    (ε : ℝ) (θ : Fin d → ℝ) (i : Fin n) : ℝ :=
  (1 / 2 : ℝ) / max |y i - (Φ *ᵥ θ) i| ε

/-- Hunter–Lange MM quadratic surrogate `G_ε(θ | θ0)` matching `croq.py:1575-1581`. -/
noncomputable def mmSurrogate {n d : ℕ} (Φ : Matrix (Fin n) (Fin d) ℝ) (y : Fin n → ℝ)
    (lam : Fin d → ℝ) (τ ε : ℝ) (θ0 θ : Fin d → ℝ) : ℝ :=
  (∑ i : Fin n, ((1 / 2 : ℝ) * huberQuadMaj ε (y i - (Φ *ᵥ θ0) i) (y i - (Φ *ᵥ θ) i) +
      (τ - 1 / 2) * (y i - (Φ *ᵥ θ) i))) +
    (1 / 2 : ℝ) * ∑ j : Fin d, lam j * (θ j) ^ 2

/-- Hunter–Lange MM normal-equation matrix `A(θ0) = Φᵀ diag(a(θ0)) Φ + diag(λ)` (`croq.py:1578`). -/
noncomputable def mmSystemMatrix {n d : ℕ} (Φ : Matrix (Fin n) (Fin d) ℝ) (y : Fin n → ℝ)
    (lam : Fin d → ℝ) (ε : ℝ) (θ0 : Fin d → ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  Φᵀ * Matrix.diagonal (mmWeights Φ y ε θ0) * Φ + Matrix.diagonal lam

/-- Hunter–Lange MM right-hand side `b(θ0) = Φᵀ diag(a(θ0)) y + (τ - 1/2) Φᵀ 1` (`croq.py:1579`). -/
noncomputable def mmSystemRhs {n d : ℕ} (Φ : Matrix (Fin n) (Fin d) ℝ) (y : Fin n → ℝ)
    (τ ε : ℝ) (θ0 : Fin d → ℝ) : Fin d → ℝ :=
  Φᵀ *ᵥ (fun i => mmWeights Φ y ε θ0 i * y i + (τ - 1 / 2))

/-- Subset 1D shift pinball loss `g_S(Δ) = ∑_{i ∈ S} ρ_τ(r_i - Δ)` for `BatchMVP` patches. -/
noncomputable def subsetShiftPinball {n : ℕ} (S : Finset (Fin n)) (r : Fin n → ℝ) (τ Δ : ℝ) : ℝ :=
  ∑ i ∈ S, pinballLoss τ (r i - Δ)

/-- Empirical coverage fraction on a subset `S` after additive shift `Δ`: `| {i ∈ S : r_i ≤ Δ} | / |S|`. -/
noncomputable def subsetCoverage {n : ℕ} (S : Finset (Fin n)) (r : Fin n → ℝ) (Δ : ℝ) : ℝ :=
  (∑ i ∈ S, if r i ≤ Δ then (1 : ℝ) else 0) / (S.card : ℝ)

/-- Clamp scalar `x` to `[lo, hi]`. -/
def clampTo (lo hi x : ℝ) : ℝ :=
  min hi (max lo x)

/-! ### Family 3: `P_perp` Subspace Escape & `L`-Layer RMS Clamp (`subspace_adapter.py`) -/

/-- Orthogonal complement projector `P_perp = I_d - U_k U_kᵀ` (`subspace_adapter.py:198`). -/
def pPerp {d k : ℕ} (U : Matrix (Fin d) (Fin k) ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  (1 : Matrix (Fin d) (Fin d) ℝ) - U * Uᵀ

/-- Parallel subspace projector `P_par = U_k U_kᵀ`. -/
def pPar {d k : ℕ} (U : Matrix (Fin d) (Fin k) ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  U * Uᵀ

/-- Exact vector RMS norm `rms(v) = √((1/D) ∑_i v_i²)`. -/
noncomputable def vecRms {D : ℕ} (v : Fin D → ℝ) : ℝ :=
  Real.sqrt (vecNormSq v / (D : ℝ))

/-- Production `ε`-stabilized RMS norm `rms_ε(v) = √((1/D) ∑_i v_i² + ε)` (`subspace_adapter.py:471`). -/
noncomputable def vecRmsEps {D : ℕ} (ε : ℝ) (v : Fin D → ℝ) : ℝ :=
  Real.sqrt (vecNormSq v / (D : ℝ) + ε)

/-- Ideal (`ε = 0`) residual norm clamp scale `min(1, η * rms(h) / rms(Δ))` (`0` when `Δ = 0` handled by `1`). -/
noncomputable def idealClampScale {D : ℕ} (η : ℝ) (h Δ : Fin D → ℝ) : ℝ :=
  if vecNorm Δ = 0 then 1 else min 1 (η * vecNorm h / vecNorm Δ)

/-- Production (`ε > 0`) residual norm clamp scale `min(1, η * rms_ε(h) / (rms_ε(Δ) + ε))` (`subspace_adapter.py:474, 706`). -/
noncomputable def prodClampScale {D : ℕ} (η ε : ℝ) (h Δ : Fin D → ℝ) : ℝ :=
  min 1 ((η * vecRmsEps ε h) / (vecRmsEps ε Δ + ε))

/-- `L`-layer linear residual rollout `h_{l+1} = (I + ΔW_l) h_l`. -/
def linearResidualRollout {D : ℕ} (dW : ℕ → Matrix (Fin D) (Fin D) ℝ) (h0 : Fin D → ℝ) :
    ℕ → (Fin D → ℝ)
  | 0 => h0
  | l + 1 => ((1 : Matrix (Fin D) (Fin D) ℝ) + dW l) *ᵥ linearResidualRollout dW h0 l

/-! ### Family 4: Canonical Thin-QR `Q_512` / MRL & Modality-Split Covariance (`_qr_subspace.py`, `fs-vpsl`) -/

/-- Prefix slice `Π_p : (Fin m → ℝ) → (Fin p → ℝ)` taking the first `p` coordinates (`p ≤ m`). -/
def prefixSlice {m p : ℕ} (hp : p ≤ m) (x : Fin m → ℝ) : Fin p → ℝ :=
  fun i => x ⟨i.val, Nat.lt_of_lt_of_le i.isLt hp⟩

/-- Ambient prefix-projector matrix `diag(1_{<p})` in `ℝ^{m × m}`. -/
def prefixProjMat {m : ℕ} (p : ℕ) : Matrix (Fin m) (Fin m) ℝ :=
  Matrix.diagonal (fun i : Fin m => if i.val < p then (1 : ℝ) else 0)

/-- Weighted empirical mean of vectors `k : ι → (Fin D → ℝ)` on subset `S` with weights `w`. -/
noncomputable def weightedMean {ι : Type*} {D : ℕ} (S : Finset ι)
    (w : ι → ℝ) (k : ι → Fin D → ℝ) (d : Fin D) : ℝ :=
  (∑ i ∈ S, w i * k i d) / (∑ i ∈ S, w i)

/-- Weighted centered empirical covariance matrix `(1 / W) ∑_{i ∈ S} w_i (k_i - μ)(k_i - μ)ᵀ`. -/
noncomputable def weightedCov {ι : Type*} {D : ℕ} (S : Finset ι)
    (w : ι → ℝ) (k : ι → Fin D → ℝ) (μ : Fin D → ℝ) : Matrix (Fin D) (Fin D) ℝ :=
  (1 / (∑ i ∈ S, w i)) • ∑ i ∈ S, w i • Matrix.vecMulVec (k i - μ) (k i - μ)

/-- Isotropic-query rank-1 deflated sketch MSE `σ_Q² * (ε_ax * λ + κ * (E_tot - λ))`. -/
def isoDeflMse (σQ2 εAx κ Etot lam : ℝ) : ℝ :=
  σQ2 * (εAx * lam + κ * (Etot - lam))

/-- Isotropic-query bare (`r = 0`) sketch MSE `σ_Q² * κ_0 * E_tot`. -/
def isoBareMse (σQ2 κ0 Etot : ℝ) : ℝ :=
  σQ2 * (κ0 * Etot)

/-! ### Family 5: Rank-Deficient Empirical Hessian `N < K` Nullspace Optimism (`fs-3lq8`, `fs-u0nb`) -/

/-- Empirical activation Hessian `Ĥ = (1 / N) Xᵀ X` for `X : Matrix (Fin N) (Fin K) ℝ`. -/
noncomputable def empiricalHessian {N K : ℕ} (X : Matrix (Fin N) (Fin K) ℝ) :
    Matrix (Fin K) (Fin K) ℝ :=
  (1 / (N : ℝ)) • (Xᵀ * X)

/-- Quadratic weight-perturbation loss `tr(ΔW H ΔWᵀ)` (`fs-3lq8`). -/
def quadWeightLoss {m K : ℕ} (ΔW : Matrix (Fin m) (Fin K) ℝ) (H : Matrix (Fin K) (Fin K) ℝ) : ℝ :=
  (ΔW * H * ΔWᵀ).trace

/-- Orthogonal projector predicate `Pᵀ = P ∧ P * P = P`. -/
def IsOrthProj {K : ℕ} (P : Matrix (Fin K) (Fin K) ℝ) : Prop :=
  Pᵀ = P ∧ P * P = P

end ConformalSubspace
