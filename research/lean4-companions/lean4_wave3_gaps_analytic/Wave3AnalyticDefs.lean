module

public import Mathlib.NumberTheory.Real.GoldenRatio
public import Mathlib.NumberTheory.ZetaValues
public import Mathlib.Data.Nat.Fib.Zeckendorf
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.Real.Pi.Bounds
public import Mathlib.Algebra.Order.Round
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.Periodic

@[expose] public section

/-!
# Wave3AnalyticDefs — Frozen Definitions for Wave 3 Analytic Theorems (`fs-f0eq`)

Self-contained definitions backing the 5 cached-Mathlib v4.36.0 analytic theorem groups
split cleanly from Pure-Init `fs-7pa9`:
1. `W3-13B` (`fs-cizv`, `fs-9uc1`): Weyl-Golden `bf16_weyl_dwa` optimal phase step `φ⁻¹`,
   centered sawtooth autocorrelation/Parseval, Fejér kernel, Ostrowski discrepancy, and
   AR(1) tracking variance.
2. `W3-11A` (`fs-z8il`): Minimax 4-direction Cauchy–Crofton `CC4_bool_xor` directional
   density, minimax bias constants `c_P*` and `c_δ*`, and salt-and-pepper speckle shifts.
3. `W3-3A` (`fs-rahx`): 3-action (`KEEP`/`CKPT`/`DROP`) vs. 2-action (`CKPT`/`DROP`)
   heterogeneous `H-Treeverse` schedule trees, exact Bellman DP, and positive-cost
   `2D-MCKP` Karp reduction from `PARTITION`.
4. `W3-9B` (`fs-rmfk`, `fs-i88d`): Quantized DeltaNet write-stagnation deadzone,
   Widrow–Kollar Gaussian self-dither bias envelope, scale-state feedback variance
   recurrence, shared-block spiky scale-jitter needle MSE, and continuous multi-head
   KKT bit allocation `b_h*`.
5. `W3-5B` (`fs-g2w7`): Grammar-masked filtered `KT(1/2)`, `Dirichlet(α₀/M)`, `PPM-C`,
   and `HPYP(d, θ)` predictive distributions, escape probabilities, `|A_t|* = 64`
   sparse-mask crossover, and binary KL divergence.

Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

namespace Wave3Analytic

open scoped BigOperators

/-! ### Group 1 (`W3-13B`): Weyl-Golden `bf16_weyl_dwa`, Sawtooth Parseval, Fejér & Ostrowski -/

/-- Inverse golden ratio `φ⁻¹ = (√5 - 1) / 2 ≈ 0.6180339887`. -/
noncomputable def phiInv : ℝ := Real.goldenRatio⁻¹

/-- Centered unit-period sawtooth rounding error `s(x) = {x} - 1/2`. -/
noncomputable def centeredSawtooth (x : ℝ) : ℝ := Int.fract x - (1 / 2 : ℝ)

/-- Exact lag-`x` autocorrelation of `centeredSawtooth`:
    `(1/2) * ({x}² - {x} + 1/6) = (1 / (2 π²)) ∑_{k ≥ 1} cos(2 π k x) / k²`. -/
noncomputable def sawtoothAutocov (x : ℝ) : ℝ :=
  (1 / 2 : ℝ) * ((Int.fract x) ^ 2 - Int.fract x + (1 / 6 : ℝ))

/-- Fejér kernel of order `N` in real cosine form:
    `F_N(θ) = 1 + 2 ∑_{k=1}^{N-1} (1 - k/N) cos(k θ)`. -/
noncomputable def fejerKernel (N : ℕ) (θ : ℝ) : ℝ :=
  1 + 2 * ∑ k ∈ Finset.Ico 1 N, (1 - (k : ℝ) / (N : ℝ)) * Real.cos ((k : ℝ) * θ)

/-- Squared modulus `|∑_{t=0}^{N-1} e^{i t θ}|² = (∑ cos(t θ))² + (∑ sin(t θ))²`. -/
noncomputable def trigSumNormSq (N : ℕ) (θ : ℝ) : ℝ :=
  (∑ t ∈ Finset.range N, Real.cos ((t : ℝ) * θ)) ^ 2 +
    (∑ t ∈ Finset.range N, Real.sin ((t : ℝ) * θ)) ^ 2

/-- Count of Weyl orbit points `{x₀ + t α}` (`0 ≤ t < N`) falling in `[a, b)`. -/
noncomputable def weylCount (α x0 a b : ℝ) (N : ℕ) : ℕ :=
  letI := Classical.propDecidable
  ((Finset.range N).filter (fun t : ℕ =>
    a ≤ Int.fract (x0 + (t : ℝ) * α) ∧ Int.fract (x0 + (t : ℝ) * α) < b)).card

/-- Single harmonic `k` term of the stationary AR(1) Weyl-DWA tracking variance
    `V_∞(ρ, α) = (1 / (2 π²)) ∑_{k ≥ 1} 1 / (k² (1 - 2 ρ cos(2 π k α) + ρ²))`. -/
noncomputable def weylAr1Term (ρ α : ℝ) (k : ℕ) : ℝ :=
  if k = 0 then 0
  else 1 / (2 * Real.pi ^ 2 * (k : ℝ) ^ 2 *
    (1 - 2 * ρ * Real.cos (2 * Real.pi * (k : ℝ) * α) + ρ ^ 2))

/-- Stationary AR(1) Weyl-DWA tracking variance `V_∞(ρ, α)`. -/
noncomputable def weylAr1Var (ρ α : ℝ) : ℝ := ∑' k : ℕ, weylAr1Term ρ α k

/-- Stationary AR(1) tracking variance under matched-`1/12` i.i.d. uniform white noise
    (subtractive random dither): `1 / (12 (1 - ρ²))`. -/
noncomputable def srAr1Var (ρ : ℝ) : ℝ := 1 / (12 * (1 - ρ ^ 2))

/-- Stationary AR(1) tracking variance under phase-averaged nonsubtractive i.i.d. stochastic
    rounding (where `∫_0^1 v(1 - v) dv = 1/6`): `1 / (6 (1 - ρ²)) = 2 · srAr1Var ρ`. -/
noncomputable def nonsubSrAr1Var (ρ : ℝ) : ℝ := 1 / (6 * (1 - ρ ^ 2))

/-- Stationary AR(1) tracking variance under round-to-nearest (`α = 0`): `1 / (12 (1 - ρ)²)`. -/
noncomputable def rtnAr1Var (ρ : ℝ) : ℝ := 1 / (12 * (1 - ρ) ^ 2)

/-! ### Group 2 (`W3-11A`): Minimax 4-Dir Cauchy–Crofton `CC4_bool_xor` & Salt-and-Pepper Speckle -/

/-- Directional crossing density of isotropic 4-direction `CC4_bool_xor`:
    `g₄(θ) = |cos θ| + |sin θ| + |cos(θ - π/4)| + |sin(θ - π/4)|`. -/
noncomputable def cc4Density (θ : ℝ) : ℝ :=
  |Real.cos θ| + |Real.sin θ| + |Real.cos (θ - Real.pi / 4)| + |Real.sin (θ - Real.pi / 4)|

/-- Directional crossing density of 2-direction Manhattan `P₄`:
    `g₂(θ) = |cos θ| + |sin θ|`. -/
noncomputable def p4Density (θ : ℝ) : ℝ :=
  |Real.cos θ| + |Real.sin θ|

/-- Exact global minimum of `cc4Density`: `1 + √2`. -/
noncomputable def cc4GMin : ℝ := 1 + Real.sqrt 2

/-- Exact global maximum of `cc4Density`: `√(4 + 2 √2)`. -/
noncomputable def cc4GMax : ℝ := Real.sqrt (4 + 2 * Real.sqrt 2)

/-- Minimax directional-bias perimeter constant `c_P* = 2 / (g_min + g_max) ≈ 0.397825`. -/
noncomputable def cc4CPerimStar : ℝ := 2 / (cc4GMin + cc4GMax)

/-- Minimax directional-bias stroke-width constant
    `c_δ* = (1 + cos(π/8)) / (4 √2 cos²(π/8)) ≈ 0.398448`. -/
noncomputable def cc4CDeltaStar : ℝ :=
  (1 + Real.cos (Real.pi / 8)) / (4 * Real.sqrt 2 * (Real.cos (Real.pi / 8)) ^ 2)

/-- Shared minimax worst-case relative error `(1 - cos(π/8)) / (1 + cos(π/8)) ≈ 0.039566`. -/
noncomputable def cc4MinimaxErr : ℝ :=
  (1 - Real.cos (Real.pi / 8)) / (1 + Real.cos (Real.pi / 8))

/-- Exact 4-connected stroke width under `m` isolated 1-pixel speckles: `2(A + m) / (P + 4m)`. -/
noncomputable def speckleStrokeP4 (A P m : ℝ) : ℝ :=
  2 * (A + m) / (P + 4 * m)

/-- Exact `CC4` stroke width under `m` isolated 1-pixel speckles (each adds `hv=4, dg=4`,
    i.e. `4 + 2√2` raw density units). -/
noncomputable def speckleStrokeCC4 (A P_cc4 c m : ℝ) : ℝ :=
  2 * (A + m) / (P_cc4 + c * (4 + 2 * Real.sqrt 2) * m)

/-! ### Group 3 (`W3-3A`): 3-Action vs. 2-Action `H-Treeverse` & `2D-MCKP` NP-Hardness -/

/-- Sum of `f i` over half-open interval `[l, m)`. -/
def sumRange (f : ℕ → ℕ) (l m : ℕ) : ℕ :=
  ∑ i ∈ Finset.Ico l m, f i

/-- Maximum single-layer tape size `a i` over half-open interval `[l, m)`. -/
def maxTape (a : ℕ → ℕ) (l m : ℕ) : ℕ :=
  (Finset.Ico l m).sup a

/-- Inductive 3-action (`KEEP`/`CKPT`/`DROP`) execution tree over layer interval `[l, r)`. -/
inductive Schedule3 : ℕ → ℕ → Type
  | leaf (l : ℕ) : Schedule3 l (l + 1)
  | keep (l r : ℕ) (hlr : l + 1 < r) (sub : Schedule3 (l + 1) r) : Schedule3 l r
  | split (l m r : ℕ) (hlm : l < m) (hmr : m < r)
      (right : Schedule3 m r) (left : Schedule3 l m) : Schedule3 l r

/-- Total extra forward recomputation cost of a 3-action schedule tree. -/
def Schedule3.recomputeCost (f : ℕ → ℕ) : {l r : ℕ} → Schedule3 l r → ℕ
  | _, _, .leaf _ => 0
  | _, _, .keep _ _ _ sub => sub.recomputeCost f
  | _, _, .split l m _ _ _ right left =>
      sumRange f l m + right.recomputeCost f + left.recomputeCost f

/-- Peak live activation + checkpoint memory of a 3-action schedule tree. -/
def Schedule3.peakMem (c a : ℕ → ℕ) : {l r : ℕ} → Schedule3 l r → ℕ
  | _, _, .leaf l => a l
  | _, _, .keep l _ _ sub => a l + sub.peakMem c a
  | _, _, .split l m _ _ _ right left =>
      max (maxTape a l m) (max (c m + right.peakMem c a) (left.peakMem c a))

/-- A schedule is 2-action (`CKPT`/`DROP` only, i.e., classical Revolve) iff it never uses `keep`. -/
def Schedule3.IsTwoAction : {l r : ℕ} → Schedule3 l r → Prop
  | _, _, .leaf _ => True
  | _, _, .keep _ _ _ _ => False
  | _, _, .split _ _ _ _ _ right left => right.IsTwoAction ∧ left.IsTwoAction

/-- Option-lifted minimum over `ℕ ∪ {+∞}` (`none` represents infeasibility). -/
def optMin : Option ℕ → Option ℕ → Option ℕ
  | none, y => y
  | x, none => x
  | some a, some b => some (min a b)

/-- Option-lifted addition over `ℕ ∪ {+∞}`. -/
def optAdd : Option ℕ → Option ℕ → Option ℕ
  | some a, some b => some (a + b)
  | _, _ => none

/-- Minimum of `g m` over `m ∈ [lo, hi)` in `Option ℕ` (`none` = `+∞`). -/
def optMinRange (lo hi : ℕ) (g : (m : ℕ) → lo ≤ m → m < hi → Option ℕ) : Option ℕ :=
  match hi with
  | 0 => none
  | hi' + 1 =>
    if h : lo ≤ hi' then
      optMin
        (optMinRange lo hi' (fun m hm1 hm2 => g m hm1 (Nat.lt_succ_of_lt hm2)))
        (g hi' h (Nat.lt_succ_self hi'))
    else none

/-- Exact heterogeneous 3-action `H-Treeverse` Bellman DP returning `some minRecompute`
    if a feasible schedule exists within memory budget `M`, else `none`. -/
def htreeverseDP (f c a : ℕ → ℕ) (l r M : ℕ) : Option ℕ :=
  if _hlr : l < r then
    if _h1 : l + 1 = r then
      if a l ≤ M then some 0 else none
    else
      let keepCand : Option ℕ :=
        if a l ≤ M then htreeverseDP f c a (l + 1) r (M - a l) else none
      let splitCand : Option ℕ :=
        optMinRange (l + 1) r (fun m _hm1 _hm2 =>
          if maxTape a l m ≤ M ∧ c m ≤ M then
            optAdd (some (sumRange f l m))
              (optAdd (htreeverseDP f c a m r (M - c m))
                (htreeverseDP f c a l m M))
          else none)
      optMin keepCand splitCand
  else none
termination_by r - l
decreasing_by
  · omega
  · omega
  · omega

/-- Concrete 4-layer heterogeneous chain parameterized by compute scale `K`:
    cheap-memory / high-compute layers `0, 2` and bulky-memory / cheap-compute layers `1, 3`. -/
def heteroF (K : ℕ) (i : ℕ) : ℕ :=
  match i with
  | 0 => 10 * K
  | 1 => 1
  | 2 => 10 * K
  | _ => 1

/-- Boundary checkpoint sizes for the 4-layer heterogeneous witness. -/
def heteroC (i : ℕ) : ℕ :=
  match i with
  | 0 => 1
  | _ => 2

/-- Full internal tape sizes for the 4-layer heterogeneous witness (`∑ a = 50`). -/
def heteroA (i : ℕ) : ℕ :=
  match i with
  | 0 => 5
  | 1 => 20
  | 2 => 5
  | _ => 20

/-- Standard NP-complete `PARTITION` decision predicate on `s : Fin n → ℕ`. -/
def PartitionYes {n : ℕ} (s : Fin n → ℕ) : Prop :=
  ∃ mask : Fin n → Bool, 2 * (∑ i : Fin n, if mask i then s i else 0) = ∑ i : Fin n, s i

/-- A 2-dimensional Multiple-Choice Knapsack Problem (`2D-MCKP`) instance with `n` classes
    and `k` options per class, two resource budgets `(capW, capD)`, and additive cost. -/
structure MCKP2DInstance (n k : ℕ) where
  w : Fin n → Fin k → ℕ
  d : Fin n → Fin k → ℕ
  cost : Fin n → Fin k → ℕ
  capW : ℕ
  capD : ℕ

/-- Feasibility of a choice assignment `x : Fin n → Fin k` under both resource budgets. -/
def MCKP2DFeasible {n k : ℕ} (inst : MCKP2DInstance n k) (x : Fin n → Fin k) : Prop :=
  (∑ i : Fin n, inst.w i (x i)) ≤ inst.capW ∧ (∑ i : Fin n, inst.d i (x i)) ≤ inst.capD

/-- Total objective cost of a choice assignment `x : Fin n → Fin k`. -/
def MCKP2DCost {n k : ℕ} (inst : MCKP2DInstance n k) (x : Fin n → Fin k) : ℕ :=
  ∑ i : Fin n, inst.cost i (x i)

/-- Explicit polynomial-size Karp reduction from `PARTITION` `(s, B)` to strictly positive-cost
    3-choice `2D-MCKP` (`0 = KEEP`, `1 = KEEP_LOSSY`, `2 = DROP` with penalty `pen`). -/
def partitionToMCKP2D (n : ℕ) (s : Fin n → ℕ) (B pen : ℕ) : MCKP2DInstance n 3 where
  w := fun i j => match j.1 with | 0 => s i | _ => 0
  d := fun i j => match j.1 with | 1 => s i | _ => 0
  cost := fun _ j => match j.1 with | 0 => 1 | 1 => 1 | _ => pen
  capW := B
  capD := B

/-! ### Group 4 (`W3-9B`): Quantized DeltaNet `Γ_c`, Scale-State Feedback & Multi-Head KKT `b_h*` -/

/-- Uniform round-to-nearest scalar quantizer of step size `Δ > 0`. -/
noncomputable def uniformRTN (Δ x : ℝ) : ℝ :=
  Δ * (round (x / Δ) : ℝ)

/-- Iterated deterministic quantized state update `S_{t+1} = Q_Δ(S_t + u)`. -/
noncomputable def quantDriftIter (Δ u S0 : ℝ) : ℕ → ℝ
  | 0 => S0
  | t + 1 => uniformRTN Δ (quantDriftIter Δ u S0 t + u)

/-- Widrow–Kollár Gaussian self-dither unsigned Fourier bias amplitude envelope at normalized
    innovation scale `Γ = σ / Δ`: `(1 / π) ∑_{k ≥ 1} (1 / k) exp(-2 π² k² Γ²)`. -/
noncomputable def widrowBiasEnvelope (Γ : ℝ) : ℝ :=
  (1 / Real.pi) * ∑' k : ℕ,
    if k = 0 then 0 else (1 / (k : ℝ)) * Real.exp (-2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * Γ ^ 2)

/-- Signed Widrow–Kollár Gaussian self-dither Fourier bias series at normalized innovation
    scale `Γ = σ / Δ` and normalized mean phase `u = μ / Δ`:
    `B(Γ; u) = -(1 / π) ∑_{k ≥ 1} ((-1)^k / k) sin(2 π k u) exp(-2 π² k² Γ²)`. -/
noncomputable def widrowSignedBias (Γ u : ℝ) : ℝ :=
  -(1 / Real.pi) * ∑' k : ℕ,
    if k = 0 then 0
    else ((-1 : ℝ) ^ k / (k : ℝ)) * Real.sin (2 * Real.pi * (k : ℝ) * u) *
      Real.exp (-2 * Real.pi ^ 2 * (k : ℝ) ^ 2 * Γ ^ 2)

/-- Closed-form self-dither crossover threshold `Γ_c(ε) = √(log(1 + 1/(π ε)) / (2 π²))`. -/
noncomputable def gammaCritSelfDither (ε : ℝ) : ℝ :=
  Real.sqrt (Real.log (1 + 1 / (Real.pi * ε)) / (2 * Real.pi ^ 2))

/-- Finite-horizon spectral gain `H_eff(g, T) = ∑_{t=0}^{T-1} g^{2t}`. -/
noncomputable def finiteHorizonGain (g : ℝ) (T : ℕ) : ℝ :=
  ∑ t ∈ Finset.range T, g ^ (2 * t)

/-- Second-moment recurrence under scale-state feedback:
    `v_{t+1} = (1 + α_q) (g² v_t + σ_u²)`. -/
noncomputable def scaleFeedbackVar (g α_q σu2 v0 : ℝ) : ℕ → ℝ
  | 0 => v0
  | t + 1 => (1 + α_q) * (g ^ 2 * scaleFeedbackVar g α_q σu2 v0 t + σu2)

/-- Shared-block symmetric quantizer step size `Δ = CF · σ / qmax` when a single spike of
    crest factor `CF = max|x| / σ` sets the shared block scale. -/
noncomputable def sharedBlockStep (CF σ qmax : ℝ) : ℝ :=
  CF * σ / qmax

/-- High-rate uniform scalar quantization noise variance `Δ² / 12`. -/
noncomputable def uniformQuantVar (Δ : ℝ) : ℝ :=
  Δ ^ 2 / 12

/-- Normalized shared-block spiky scale-jitter MSE on an untouched needle co-blocked with
    crest factor `CF`, RMS scale `σ`, and quantizer max integer `qmax` over horizon `T`,
    derived from `uniformQuantVar (sharedBlockStep CF σ qmax) / σ²`. -/
noncomputable def needleJitterMSE (g CF σ qmax : ℝ) (T : ℕ) : ℝ :=
  finiteHorizonGain g T * (uniformQuantVar (sharedBlockStep CF σ qmax) / σ ^ 2)

/-- Continuous multi-head KKT optimal bit allocation
    `b_h* = b̄ + (1 / 2) log₂ W_h - (1 / (2 H)) ∑_j log₂ W_j`. -/
noncomputable def kktBitAlloc {H : ℕ} (W : Fin H → ℝ) (bBar : ℝ) (h : Fin H) : ℝ :=
  bBar + (Real.log (W h) - (∑ j : Fin H, Real.log (W j)) / (H : ℝ)) / (2 * Real.log 2)

/-- Total multi-head quantization distortion `∑_h W_h · 2^{-2 b_h}`. -/
noncomputable def multiHeadDistortion {H : ℕ} (W b : Fin H → ℝ) : ℝ :=
  ∑ h : Fin H, W h * (2 : ℝ) ^ (-2 * b h)

/-! ### Group 5 (`W3-5B`): Grammar-Masked Sparse Escape `|A_t|* = 64` `HPYP` vs. `PPM-C` / `Dirichlet` / `KT` -/

/-- Total filtered count over active legal mask `A`. -/
def activeTotalCount {α : Type*} (c : α → ℕ) (A : Finset α) : ℕ :=
  ∑ x ∈ A, c x

/-- Active legal token types with strictly positive observed count. -/
def activeSeenTypes {α : Type*} (c : α → ℕ) (A : Finset α) : Finset α :=
  A.filter (fun x => 0 < c x)

/-- Grammar-masked `KT(1/2)` predictive probability on active legal mask `A`. -/
noncomputable def ktProb {α : Type*} (c : α → ℕ) (A : Finset α) (x : α) : ℝ :=
  ((c x : ℝ) + 1 / 2) / ((activeTotalCount c A : ℝ) + (A.card : ℝ) / 2)

/-- Grammar-masked symmetric `Dirichlet(α₀ / |A|)` predictive probability on `A`. -/
noncomputable def dirProb {α : Type*} (α₀ : ℝ) (c : α → ℕ) (A : Finset α) (x : α) : ℝ :=
  ((c x : ℝ) + α₀ / (A.card : ℝ)) / ((activeTotalCount c A : ℝ) + α₀)

/-- Grammar-masked `PPM-C` predictive probability on active legal mask `A` (zero-leakage
    filtered before computing `k ≥ |A|` escape). -/
noncomputable def ppmcProb {α : Type*} (c : α → ℕ) (A : Finset α) (x : α) : ℝ :=
  let n := activeTotalCount c A
  let u := (activeSeenTypes c A).card
  let M := A.card
  if n = 0 then 1 / (M : ℝ)
  else if u = M then (c x : ℝ) / (n : ℝ)
  else if 0 < c x then (c x : ℝ) / ((n : ℝ) + (u : ℝ))
  else ((u : ℝ) / ((n : ℝ) + (u : ℝ))) / ((M : ℝ) - (u : ℝ))

/-- Grammar-masked interpolated `HPYP(d, θ)` predictive probability on `A` with uniform base `1/|A|`. -/
noncomputable def hpypProb {α : Type*} (d θ : ℝ) (c : α → ℕ) (A : Finset α) (x : α) : ℝ :=
  let n : ℝ := (activeTotalCount c A : ℝ)
  let u : ℝ := ((activeSeenTypes c A).card : ℝ)
  let M : ℝ := (A.card : ℝ)
  ((if 0 < c x then (c x : ℝ) - d else 0) + (θ + d * u) / M) / (n + θ)

/-- Grammar-masked exclusion-mode `HPYP(d, θ)` predictive probability on `A` (parallel to `PPM-C`:
    when `0 < n` and `u < |A|`, the entire backoff weight `(θ + d u) / (n + θ)` is routed onto
    the `|A| - u` unseen legal tokens). -/
noncomputable def hpypExclProb {α : Type*} (d θ : ℝ) (c : α → ℕ) (A : Finset α) (x : α) : ℝ :=
  let n := activeTotalCount c A
  let u := (activeSeenTypes c A).card
  let M := A.card
  if n = 0 then 1 / (M : ℝ)
  else if u = M then ((c x : ℝ) - d + (θ + d * (u : ℝ)) / (M : ℝ)) / ((n : ℝ) + θ)
  else if 0 < c x then ((c x : ℝ) - d) / ((n : ℝ) + θ)
  else ((θ + d * (u : ℝ)) / ((n : ℝ) + θ)) / ((M : ℝ) - (u : ℝ))

/-- Total escape mass of `KT(1/2)` onto `M - u` unseen legal tokens: `(M - u) / (2n + M)`. -/
noncomputable def ktEscape (n u M : ℝ) : ℝ :=
  (M - u) / (2 * n + M)

/-- Exclusion-mode unseen escape mass of `hpypExclProb` (equivalently total backoff weight of
    interpolated `hpypProb`): `(θ + d u) / (n + θ)`. -/
noncomputable def hpypEscape (d θ n u : ℝ) : ℝ :=
  (θ + d * u) / (n + θ)

/-- Total unseen-token probability mass of interpolated `hpypProb`:
    `((M - u) / M) * hpypEscape d θ n u`. -/
noncomputable def hpypInterpUnseen (d θ n u M : ℝ) : ℝ :=
  ((M - u) / M) * hpypEscape d θ n u

/-- Exclusion-mode unseen escape mass of `PPM-C`: `u / (n + u)`. -/
noncomputable def ppmcEscape (n u : ℝ) : ℝ :=
  u / (n + u)

/-- Exact sparse-mask unseen-mass crossover for exclusion-mode `hpypExclProb` vs. `ktProb`:
    `M*(d, θ, n, u) = (u(n + θ) + 2n(θ + du)) / (n - du)` where
    `hpypEscape d θ n u < ktEscape n u M ↔ M* < M`. -/
noncomputable def escapeCrossoverM (d θ n u : ℝ) : ℝ :=
  (u * (n + θ) + 2 * n * (θ + d * u)) / (n - d * u)

/-- Exact sparse-mask unseen-mass crossover for interpolated `hpypProb` vs. `ktProb`
    (equivalently, total backoff weight `(θ + du)/(n + θ)` vs. `KT` total prior weight
    `(M/2)/(n + M/2)`): `M*_interp(d, θ, n, u) = 2 n (θ + du) / (n - du)`. -/
noncomputable def escapeCrossoverMInterp (d θ n u : ℝ) : ℝ :=
  (2 * n * (θ + d * u)) / (n - d * u)

/-- Binary Kullback–Leibler divergence in nats:
    `D_KL(p ‖ q) = p ln(p/q) + (1 - p) ln((1 - p)/(1 - q))`. -/
noncomputable def binaryKL (p q : ℝ) : ℝ :=
  p * Real.log (p / q) + (1 - p) * Real.log ((1 - p) / (1 - q))

end Wave3Analytic
