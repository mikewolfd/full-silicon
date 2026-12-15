/-
  KVMemoryDefs.lean
  =================
  Self-contained definitions for Wave 2 Lean 4 Formalization Suite 1
  (Open-Math Clusters 4 & 5 — KV & Memory Barriers, ticket `fs-ohy7`):
    1. Cluster 4B: Half-Bit KV Distractor-Floor Impossibility, integer-tier
       corollaries, and linear-value / KL / MGF salience thresholds.
    2. Cluster 4A-det: Exact all-orders `1/Z + ψ(δ)` softmax identity,
       Jensen denominator bound, weighted spectral-`χ²` bound, `χ²` box-duality
       inequality, and uniform Kantorovich `sinh²(η)` corollary + attainment.
    3. Cluster 4C-2: Causal pre-query hybrid memory zero-error counting converse,
       finite-alphabet Fano error converse, and constructive query-first
       counterexample (`B_kv = 0, B_rec = b, P_e = 0` for all `m ≥ 1`).
    4. Cluster 5A-alg: Euclidean Lance–Williams Ward recurrence & greedy
       monotonicity, RAHT AC basis orthonormality / Ward-energy / exact support
       & 0-pre-echo theorem, Ky Fan maximum principle, and discrete Shannon
       entropy / binary-KL effective-rank wall.

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fintype.Card

open scoped BigOperators

/-! ### 1. Cluster 4B: Salience-Oracle Bit-Rate Noise & Linear/KL/MGF Thresholds -/

/-- Bit-rate logit noise standard deviation `σ(b) = σ₀ · 2^{-b}`. -/
noncomputable def quantSigma (σ0 b : ℝ) : ℝ :=
  σ0 * (2 : ℝ) ^ (-b)

/-- Second-order KL / linear-value capture threshold `r_KL^* = (4^{-b_lo} - 4^{-b_bar}) / (4^{-b_lo} - 4^{-b_hi})`. -/
noncomputable def rKLThreshold (b_lo b_bar b_hi : ℝ) : ℝ :=
  ((4 : ℝ) ^ (-b_lo) - (4 : ℝ) ^ (-b_bar)) / ((4 : ℝ) ^ (-b_lo) - (4 : ℝ) ^ (-b_hi))

/-- Exact Gaussian Jensen-MGF capture threshold `r_MGF^* = (e^{σ_lo²/2} - e^{σ_bar²/2}) / (e^{σ_lo²/2} - e^{σ_hi²/2})`. -/
noncomputable def rMGFThreshold (σ_lo σ_bar σ_hi : ℝ) : ℝ :=
  (Real.exp (σ_lo ^ 2 / 2) - Real.exp (σ_bar ^ 2 / 2)) /
    (Real.exp (σ_lo ^ 2 / 2) - Real.exp (σ_hi ^ 2 / 2))

/-! ### 2. Cluster 4A-det: Softmax Tilt, `ψ(δ)`, Weighted Values, and `χ²` Box Duality -/

/-- Finite probability distribution on `Fin L`. -/
def isProbDist {L : ℕ} (a : Fin L → ℝ) : Prop :=
  (∀ i : Fin L, 0 ≤ a i) ∧ (∑ i : Fin L, a i = 1)

/-- Strictly positive finite probability distribution on `Fin L` (e.g., softmax output). -/
def isPosProbDist {L : ℕ} (a : Fin L → ℝ) : Prop :=
  (∀ i : Fin L, 0 < a i) ∧ (∑ i : Fin L, a i = 1)

/-- Softmax probability distribution on `Fin L`: `softmax(z)_i = e^{z_i} / ∑_j e^{z_j}`. -/
noncomputable def softmaxVec {L : ℕ} (z : Fin L → ℝ) (i : Fin L) : ℝ :=
  Real.exp (z i) / ∑ j : Fin L, Real.exp (z j)

/-- Nonlinear exponential remainder `ψ(x) = e^x - 1 - x ≥ 0`. -/
noncomputable def softmaxPsi (x : ℝ) : ℝ :=
  Real.exp x - 1 - x

/-- Exponential tilt partition function `Z = ∑_i â_i e^{δ_i}`. -/
noncomputable def tiltZ {L : ℕ} (a_hat δ : Fin L → ℝ) : ℝ :=
  ∑ i : Fin L, a_hat i * Real.exp (δ i)

/-- Perturbed softmax probability vector `a_i = â_i e^{δ_i} / Z`. -/
noncomputable def tiltedProb {L : ℕ} (a_hat δ : Fin L → ℝ) (i : Fin L) : ℝ :=
  a_hat i * Real.exp (δ i) / tiltZ a_hat δ

/-- Pearson `χ²`-divergence `χ²(a ‖ â) = ∑_i (a_i - â_i)² / â_i`. -/
noncomputable def chi2Div {L : ℕ} (a a_hat : Fin L → ℝ) : ℝ :=
  ∑ i : Fin L, (a i - a_hat i) ^ 2 / a_hat i

/-- Dual box-bound functional `Φ(λ) = ∑_i â_i max(l_i² - 2λ l_i, r_i² - 2λ r_i)` where `l_i = e^{-η_i}, r_i = e^{η_i}`. -/
noncomputable def boxDualPhi {L : ℕ} (a_hat η : Fin L → ℝ) (lam : ℝ) : ℝ :=
  ∑ i : Fin L, a_hat i *
    max ((Real.exp (-η i)) ^ 2 - 2 * lam * Real.exp (-η i))
        ((Real.exp (η i)) ^ 2 - 2 * lam * Real.exp (η i))

/-- Weighted vector sum `∑_i w_i V_{i, d}` in `ℝ^D`. -/
def weightedVecSum {L D : ℕ} (w : Fin L → ℝ) (V : Fin L → Fin D → ℝ) (d : Fin D) : ℝ :=
  ∑ i : Fin L, w i * V i d

/-- Euclidean inner product `⟨u, v⟩ = ∑_d u_d v_d` on `Fin D → ℝ`. -/
def vecInner {D : ℕ} (u v : Fin D → ℝ) : ℝ :=
  ∑ d : Fin D, u d * v d

/-- Squared Euclidean norm `‖u‖₂² = ∑_d u_d²` on `Fin D → ℝ`. -/
def vecSqNorm {D : ℕ} (u : Fin D → ℝ) : ℝ :=
  ∑ d : Fin D, (u d) ^ 2

/-! ### 3. Cluster 4C-2: Discrete Shannon Entropy & Causal Hybrid Memory Error -/

/-- Binary entropy in nats `h_nat(p) = -p ln p - (1 - p) ln(1 - p)` (with `0 · ln 0 = 0`). -/
noncomputable def binaryEntropyNat (p : ℝ) : ℝ :=
  -(p * Real.log p) - ((1 - p) * Real.log (1 - p))

/-- Binary entropy in bits `h₂(p) = h_nat(p) / ln 2`. -/
noncomputable def binaryEntropyBits (p : ℝ) : ℝ :=
  binaryEntropyNat p / Real.log 2

/-- Discrete Shannon entropy in nats `H(p) = -∑_x p(x) ln p(x)` (with `0 · ln 0 = 0`). -/
noncomputable def shannonEntropyNat {α : Type*} [Fintype α] (p : α → ℝ) : ℝ :=
  -∑ x : α, p x * Real.log (p x)

/-- Average associative-recall query error `P_e` of a causal pre-query hybrid encoder/decoder over uniform `(X, I)`. -/
noncomputable def avgQueryError {m b B_kv B_rec : ℕ}
    (enc : (Fin m → Fin (2 ^ b)) → Fin (2 ^ B_kv) × Fin (2 ^ B_rec))
    (dec : Fin (2 ^ B_kv) × Fin (2 ^ B_rec) → Fin m → Fin (2 ^ b)) : ℝ :=
  (∑ X : Fin m → Fin (2 ^ b), ∑ i : Fin m,
      if dec (enc X) i ≠ X i then (1 : ℝ) else 0) /
    ((m : ℝ) * ((2 ^ b : ℕ) : ℝ) ^ m)

/-- Token-by-token causal streaming recurrent state update after observing query `q` first. -/
def queryFirstStreamAux {m b : ℕ} (q : Fin m) (X : Fin m → Fin (2 ^ b)) :
    (t : ℕ) → t ≤ m → Fin (2 ^ b)
  | 0, _ => ⟨0, Nat.two_pow_pos b⟩
  | t + 1, ht =>
      let prev := queryFirstStreamAux q X t (Nat.le_of_succ_le ht)
      let tok : Fin m := ⟨t, ht⟩
      if tok = q then X tok else prev

/-- Streaming query-first encoder (`B_kv = 0, B_rec = b`) scanning `X 0, ..., X (m-1)` into a single `b`-bit register. -/
def queryFirstEnc {m b : ℕ} (q : Fin m) (X : Fin m → Fin (2 ^ b)) :
    Fin (2 ^ 0) × Fin (2 ^ b) :=
  (⟨0, by decide⟩, queryFirstStreamAux q X m (le_refl m))

/-- Constructive query-first decoder returning the stored `b`-bit recurrent state. -/
def queryFirstDec {b : ℕ} (state : Fin (2 ^ 0) × Fin (2 ^ b)) : Fin (2 ^ b) :=
  state.2

/-- Average associative-recall query error of the streaming query-first architecture over uniform `(X, q)`. -/
noncomputable def queryFirstAvgError (m b : ℕ) : ℝ :=
  (∑ X : Fin m → Fin (2 ^ b), ∑ q : Fin m,
      if queryFirstDec (queryFirstEnc q X) ≠ X q then (1 : ℝ) else 0) /
    ((m : ℝ) * ((2 ^ b : ℕ) : ℝ) ^ m)

/-! ### 4. Cluster 5A-alg: Ward-RAHT, Lance–Williams, Ky Fan, and Binary-KL Effective Rank -/

/-- Euclidean Ward merge energy `Δ_Ward(A, B) = (w_A w_B / (w_A + w_B)) ‖μ_A - μ_B‖₂²`. -/
noncomputable def wardDelta {D : ℕ} (wA : ℝ) (μA : Fin D → ℝ) (wB : ℝ) (μB : Fin D → ℝ) : ℝ :=
  (wA * wB / (wA + wB)) * ∑ d : Fin D, (μA d - μB d) ^ 2

/-- Merged cluster centroid `μ_{AB} = (w_A μ_A + w_B μ_B) / (w_A + w_B)`. -/
noncomputable def mergedMean {D : ℕ} (wA : ℝ) (μA : Fin D → ℝ) (wB : ℝ) (μB : Fin D → ℝ)
    (d : Fin D) : ℝ :=
  (wA * μA d + wB * μB d) / (wA + wB)

/-- Active Ward cluster with strictly positive weight and centroid in `ℝ^D`. -/
structure WardCluster (D : ℕ) where
  weight : ℝ
  weight_pos : 0 < weight
  mean : Fin D → ℝ

/-- Pairwise Ward merge cost between two `WardCluster`s. -/
noncomputable def clusterDelta {D : ℕ} (A B : WardCluster D) : ℝ :=
  wardDelta A.weight A.mean B.weight B.mean

/-- Merged `WardCluster` of `A` and `B`. -/
noncomputable def mergeCluster {D : ℕ} (A B : WardCluster D) : WardCluster D where
  weight := A.weight + B.weight
  weight_pos := add_pos A.weight_pos B.weight_pos
  mean := mergedMean A.weight A.mean B.weight B.mean

/-- `(p, q)` attains the minimum pairwise Ward merge cost `Δ` among distinct clusters in `C`. -/
def IsMinPairCost {D k : ℕ} (C : Fin k → WardCluster D) (p q : Fin k) (Δ : ℝ) : Prop :=
  p ≠ q ∧ clusterDelta (C p) (C q) = Δ ∧
    ∀ u v : Fin k, u ≠ v → Δ ≤ clusterDelta (C u) (C v)

/-- One greedy Ward agglomerative merge step replacing a min-cost pair `(p, q)` in `C₁` by its merge in `C₂`. -/
def WardGreedyTransition {D k₁ k₂ : ℕ}
    (C₁ : Fin k₁ → WardCluster D) (C₂ : Fin k₂ → WardCluster D) (Δ : ℝ) : Prop :=
  ∃ (p q : Fin k₁) (m_idx : Fin k₂) (embed : {r : Fin k₂ // r ≠ m_idx} → Fin k₁),
    IsMinPairCost C₁ p q Δ ∧
    Function.Injective embed ∧
    C₂ m_idx = mergeCluster (C₁ p) (C₁ q) ∧
    ∀ r : {r : Fin k₂ // r ≠ m_idx},
      embed r ≠ p ∧ embed r ≠ q ∧ C₂ r.1 = C₁ (embed r)

/-- Sample centroid `μ_A` of a finite leaf cluster `A ⊆ Fin n`. -/
noncomputable def clusterMean {n D : ℕ} (X : Fin n → Fin D → ℝ) (A : Finset (Fin n))
    (d : Fin D) : ℝ :=
  (∑ i ∈ A, X i d) / (A.card : ℝ)

/-- Orthogonal RAHT AC basis row vector for disjoint clusters `(A, B)`. -/
noncomputable def rahtAC {n : ℕ} (A B : Finset (Fin n)) (i : Fin n) : ℝ :=
  if i ∈ A then
    -Real.sqrt ((B.card : ℝ) / ((A.card : ℝ) * ((A.card : ℝ) + (B.card : ℝ))))
  else if i ∈ B then
    Real.sqrt ((A.card : ℝ) / ((B.card : ℝ) * ((A.card : ℝ) + (B.card : ℝ))))
  else
    0

/-- 1-bit tier reconstruction leakage into leaf `i`, coordinate `d` under 2-tier RAHT (top `k` merges at 4-bit, bottom `m - k` merges at 1-bit). -/
noncomputable def raht1BitLeakage {n m D : ℕ}
    (left right : Fin m → Finset (Fin n)) (k : ℕ)
    (err : Fin m → Fin D → ℝ) (i : Fin n) (d : Fin D) : ℝ :=
  ∑ t : Fin m, if t.val < m - k then rahtAC (left t) (right t) i * err t d else 0

/-- A valid hierarchical agglomerative merge sequence over `Fin n` starting from singletons and ending at `{Finset.univ}`. -/
structure ValidRAHTMergeTree (n m : ℕ) where
  left : Fin m → Finset (Fin n)
  right : Fin m → Finset (Fin n)
  part : Fin (m + 1) → Finset (Finset (Fin n))
  init_singletons : part 0 = Finset.univ.image (fun i : Fin n => ({i} : Finset (Fin n)))
  final_root : part (Fin.last m) = {Finset.univ}
  left_mem : ∀ t : Fin m, left t ∈ part t.castSucc
  right_mem : ∀ t : Fin m, right t ∈ part t.castSucc
  left_ne_right : ∀ t : Fin m, left t ≠ right t
  step_update : ∀ t : Fin m,
    part t.succ = insert (left t ∪ right t) (((part t.castSucc).erase (left t)).erase (right t))

/-- Exact RAHT AC energy `E_t = ‖u_{AC,t}ᵀ X‖₂²` at merge step `t` of a merge tree `T`. -/
noncomputable def rahtMergeEnergy {n m D : ℕ}
    (T : ValidRAHTMergeTree n m) (X : Fin n → Fin D → ℝ) (t : Fin m) : ℝ :=
  ∑ d : Fin D, (∑ j : Fin n, rahtAC (T.left t) (T.right t) j * X j d) ^ 2

/-- Greedy Ward agglomerative selection predicate on a hierarchical merge tree `T` over data matrix `X`. -/
def IsGreedyWardTree {n m D : ℕ}
    (T : ValidRAHTMergeTree n m) (X : Fin n → Fin D → ℝ) : Prop :=
  ∀ (t : Fin m) (A B : Finset (Fin n)),
    A ∈ T.part t.castSucc → B ∈ T.part t.castSucc → A ≠ B →
    wardDelta ((T.left t).card : ℝ) (clusterMean X (T.left t))
              ((T.right t).card : ℝ) (clusterMean X (T.right t)) ≤
    wardDelta (A.card : ℝ) (clusterMean X A) (B.card : ℝ) (clusterMean X B)

/-- Row-orthonormality of `Q : Fin k → Fin n → ℝ`. -/
def isOrthonormalRows {k n : ℕ} (Q : Fin k → Fin n → ℝ) : Prop :=
  ∀ r s : Fin k, vecInner (Q r) (Q s) = if r = s then 1 else 0

/-- PSD quadratic form `qᵀ (∑_j λ_j v_j v_jᵀ) q = ∑_j λ_j ⟨q, v_j⟩²`. -/
def spectralQuadForm {m n : ℕ} (lam : Fin m → ℝ) (v : Fin m → Fin n → ℝ) (q : Fin n → ℝ) : ℝ :=
  ∑ j : Fin m, lam j * (vecInner q (v j)) ^ 2

/-- Binary KL divergence `d_KL(a ‖ q) = a ln(a/q) + (1 - a) ln((1 - a)/(1 - q))` (with `0 · ln 0 = 0`). -/
noncomputable def binaryKL (a q : ℝ) : ℝ :=
  a * Real.log (a / q) + (1 - a) * Real.log ((1 - a) / (1 - q))

/-- Spectral effective rank `r_eff(p) = exp(H_nat(p))`. -/
noncomputable def effectiveRank {m : ℕ} (p : Fin m → ℝ) : ℝ :=
  Real.exp (shannonEntropyNat p)

/-- Energy fraction captured in the first `k` indices `r.val < k`. -/
noncomputable def topKEnergyFrac {m : ℕ} (E : Fin m → ℝ) (k : ℕ) : ℝ :=
  (∑ r : Fin m, if r.val < k then E r else 0) / (∑ r : Fin m, E r)

/-- Normalized discrete energy distribution `p_j = λ_j / ∑_l λ_l`. -/
noncomputable def normalizeDist {m : ℕ} (lam : Fin m → ℝ) (j : Fin m) : ℝ :=
  lam j / ∑ l : Fin m, lam l
