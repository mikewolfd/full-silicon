/-
  Paper8OCRDefs.lean
  ==================
  Self-contained definitions for Paper #8 (`research/08-gated-vlms-attention-hallucination/main.tex`)
  and the companion T2B track (`Paper8T2BCompanionSpec.lean` / `Paper8T2BCompanionProofs.lean`):

  Paper #8 (`main.tex`) core definitions:
    - Finite probability distributions, total variation distance, softmax, Euclidean norm
    - Exact sharp single-subset softmax TV envelope `Φ(α, Δ)` (`phiBranchF`, `phiBranchG`,
      `phiX1Star`, `phiY2Star`, `phiEnvelope`, Theorem 1)
    - Exact Split-Conformal Risk Control (`+B/(n+1)`, left-continuous strict `<` and
      right-continuous non-strict `≤` negative control, Theorem 2 Part 1)

  Companion T2B track definitions (outside Paper #8's published `main.tex`):
    - Tie-adjusted AUROC kernel & score (`aurocKernel`, `aurocScore`)
    - Async ANE overlap latency roofline (`asyncANELatency`) & raw multiset deficit (`rawMultisetDeficit`)

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Data.Nat.Choose.Central
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

open scoped BigOperators

/-! ### 1. Finite Distributions, TV Distance, Softmax, and Euclidean Norm -/

/-- Finite probability distribution on `Fin N`. -/
def p8IsProbDist {N : ℕ} (p : Fin N → ℝ) : Prop :=
  (∀ i : Fin N, 0 ≤ p i) ∧ (∑ i : Fin N, p i = 1)

/-- Total variation distance `(1/2) ∑_i |p_i - q_i|` on `Fin N`. -/
noncomputable def p8TVDist {N : ℕ} (p q : Fin N → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ i : Fin N, |p i - q i|

/-- Softmax probability distribution on `Fin V`. -/
noncomputable def p8Softmax {V : ℕ} (z : Fin V → ℝ) (y : Fin V) : ℝ :=
  Real.exp (z y) / ∑ y' : Fin V, Real.exp (z y')

/-- Euclidean norm on `Fin d → ℝ`. -/
noncomputable def p8Norm {d : ℕ} (u : Fin d → ℝ) : ℝ :=
  Real.sqrt (∑ c : Fin d, (u c) ^ 2)

/-! ### 2. Exact Sharp Softmax TV Envelope `Φ(α, Δ)` (Paper #8 Theorem 1) -/

/-- Branch-1 sign-regime TV function `f(x) = a x / (c₀ + d x) - x`. -/
noncomputable def phiBranchF (a b α x : ℝ) : ℝ :=
  let c0 := (1 - α) + α * b
  let d := a - b
  (a * x) / (c0 + d * x) - x

/-- Branch-2 sign-regime TV function `g(y) = y (1 - b / (c₁ - d y))`. -/
noncomputable def phiBranchG (a b α y : ℝ) : ℝ :=
  let c1 := (1 - α) + α * a
  let d := a - b
  y * (1 - b / (c1 - d * y))

/-- Clipped Branch-1 maximizer `x₁⋆ = clip_{[0, α]}((√(a c₀) - c₀) / (a - b))`. -/
noncomputable def phiX1Star (α Δ : ℝ) : ℝ :=
  let a := Real.exp Δ
  let b := Real.exp (-Δ)
  let c0 := (1 - α) + α * b
  min α (max 0 ((Real.sqrt (a * c0) - c0) / (a - b)))

/-- Clipped Branch-2 maximizer `y₂⋆ = clip_{[0, α]}((c₁ - √(b c₁)) / (a - b))`. -/
noncomputable def phiY2Star (α Δ : ℝ) : ℝ :=
  let a := Real.exp Δ
  let b := Real.exp (-Δ)
  let c1 := (1 - α) + α * a
  min α (max 0 ((c1 - Real.sqrt (b * c1)) / (a - b)))

/-- Exact sharp single-subset softmax TV envelope `Φ(α, Δ)` (Paper #8 Theorem 1). -/
noncomputable def phiEnvelope (α Δ : ℝ) : ℝ :=
  if α ≤ 0 ∨ Δ ≤ 0 then 0
  else if 1 ≤ α then Real.tanh (Δ / 2)
  else
    let a := Real.exp Δ
    let b := Real.exp (-Δ)
    max (phiBranchF a b α (phiX1Star α Δ)) (phiBranchG a b α (phiY2Star α Δ))

/-! ### 3. Exact Split-Conformal Risk Control (`+B/(n+1)`, Left-Continuous Strict `<`) -/

/-- Extended-real Split-CRC threshold `λ ∈ {-∞} ∪ ℝ ∪ {+∞}`. -/
inductive CRCLambda where
  | negInf : CRCLambda
  | finite : ℝ → CRCLambda
  | posInf : CRCLambda

/-- Left-continuous strict-`<` thresholded loss `l_λ(s, l) = l · 1[s < λ]`. -/
noncomputable def crcEvalStrictLt (s l : ℝ) (lam : CRCLambda) : ℝ :=
  match lam with
  | CRCLambda.posInf => l
  | CRCLambda.negInf => 0
  | CRCLambda.finite u => if s < u then l else 0

/-- Right-continuous non-strict-`≤` thresholded loss (negative control). -/
noncomputable def crcEvalNonStrictLe (s l : ℝ) (lam : CRCLambda) : ℝ :=
  match lam with
  | CRCLambda.posInf => l
  | CRCLambda.negInf => 0
  | CRCLambda.finite u => if s ≤ u then l else 0

/-- Exact Split-CRC calibration rule on calibration indices `cal ⊆ Fin m` (total size `m = n + 1`):
returns `+∞` if `∑_{i ∈ cal} l_i + B ≤ m α`, `-∞` if no calibration score is feasible, else
the largest `u ∈ {s_i : i ∈ cal}` satisfying `(∑_{i ∈ cal, s_i < u} l_i + B) ≤ m α`. -/
noncomputable def crcCalibrateLeftCont {m : ℕ} (cal : Finset (Fin m))
    (s l : Fin m → ℝ) (α B : ℝ) : CRCLambda :=
  open Classical in
  let rhs := (m : ℝ) * α
  if (∑ i ∈ cal, l i) + B ≤ rhs then
    CRCLambda.posInf
  else
    let feas := (cal.image s).filter (fun u =>
      (∑ i ∈ cal.filter (fun j => s j < u), l i) + B ≤ rhs)
    if h : feas.Nonempty then
      CRCLambda.finite (feas.max' h)
    else
      CRCLambda.negInf

/-- Negative control 1 calibration rule: exact mathematical supremum over `ℝ` for non-strict `≤`
loss `l_λ^{≤}(x, y) = l · 1[s ≤ λ]` (mirrors `_crc_lambda_right_cont_sup` in Paper #8's
`verify_stdlib.py`). Returns `+∞` if `∑_{i ∈ cal} l_i + B ≤ m α`, `-∞` if `m α < B`, else the
smallest unique score `u ∈ {s_i : i ∈ cal}` where `(∑_{i ∈ cal, s_i ≤ u} l_i) + B > m α`. -/
noncomputable def crcCalibrateRightContSup {m : ℕ} (cal : Finset (Fin m))
    (s l : Fin m → ℝ) (α B : ℝ) : CRCLambda :=
  open Classical in
  let rhs := (m : ℝ) * α
  if (∑ i ∈ cal, l i) + B ≤ rhs then
    CRCLambda.posInf
  else if rhs < B then
    CRCLambda.negInf
  else
    let viol := (cal.image s).filter (fun u =>
      rhs < (∑ i ∈ cal.filter (fun j => s j ≤ u), l i) + B)
    if h : viol.Nonempty then
      CRCLambda.finite (viol.min' h)
    else
      CRCLambda.posInf

/-! ### 4. Companion T2B Track Definitions (Outside Paper #8 Published `main.tex`) -/

/-- Tie-adjusted pairwise ranking kernel `1[y > x] + (1/2) 1[y = x]`. -/
noncomputable def aurocKernel (x y : ℝ) : ℝ :=
  if x < y then 1 else if x = y then (1 / 2 : ℝ) else 0

/-- Exact tie-adjusted AUROC `P(s(X₁) > s(X₀)) + (1/2) P(s(X₁) = s(X₀))` for `X₀ ~ P₀, X₁ ~ Q`. -/
noncomputable def aurocScore {N : ℕ} (s P₀ Q : Fin N → ℝ) : ℝ :=
  ∑ i : Fin N, ∑ j : Fin N, P₀ i * Q j * aurocKernel (s i) (s j)

/-- Exact asynchronous ANE-overlapped latency roofline (T2B Theorem 2E). -/
def asyncANELatency (T_ipc T_gpu T_ane T_cpu η_bw γ_ane : ℝ) : ℝ :=
  T_ipc + max ((1 + η_bw) * T_gpu) (γ_ane * T_ane) + T_cpu

/-- Raw exact-match multiset deficit `|A \_{mset} O| = ∑_w max(0, n_A(w) - n_O(w))`. -/
def rawMultisetDeficit {W : ℕ} (nA nO : Fin W → ℝ) : ℝ :=
  ∑ w : Fin W, max 0 (nA w - nO w)
