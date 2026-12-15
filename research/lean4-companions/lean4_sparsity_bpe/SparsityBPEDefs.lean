/-
  SparsityBPEDefs.lean
  ====================
  Self-contained pure-math definitions for Wave 2 Open-Math Clusters 5 & 6
  (ticket `fs-ohy7`, Suite 2: Dense Sparsity Roofline & BPE/MIPS Barriers):
    - Target 6A: Exact Amdahl gate, finite-set activation supports, idealized
      zero-overhead clustered/shared-hot roofline models (`tPlain`, `tSerial`,
      `tGlobal`, `sDownPlain`, `sDownGlobal`), and topic-capacity density ratios
    - Target 5B-alg: Cyclic rotations, unique-minimum sentinel termination,
      suffix arrays, BWT / `F` / `Ψ` / `LF` maps, exact run counts `rBWT` and
      symbol-bounded `rPsi`, Fibonacci words, BPE pair merges, and ID orderings
    - Target 5C-alg: Independent batch-union fraction `fUnion`, amortized IVF
      bandwidth, and closed-form Shannon Gaussian RD expression `shannonIvfRhoSqMax`

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Analysis.Convex.Function
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Sort
import Mathlib.Data.List.Lex
import Mathlib.GroupTheory.Perm.Basic

open scoped BigOperators

/-! ### 1. Target 6A: Dense Activation Sparsity Roofline & Amdahl Models (`B > 0`) -/

/-- Amdahl end-to-end speedup `S_E2E(f_down, S_down) = 1 / (1 - f_down * (1 - 1 / S_down))`. -/
noncomputable def amdahlE2E (f_down s_down : ℝ) : ℝ :=
  1 / (1 - f_down * (1 - 1 / s_down))

/-- Exact required `down_proj` speedup `f_down / (f_down - (1 - 1 / S_target))`. -/
noncomputable def amdahlReqDown (f_down s_target : ℝ) : ℝ :=
  f_down / (f_down - (1 - 1 / s_target))

/-- Batch-wide union of active intermediate channels `⋃_{b : Fin B} M_b`. -/
def activeBatchUnion {B I : ℕ} (M : Fin B → Finset (Fin I)) : Finset (Fin I) :=
  Finset.univ.biUnion M

/-- Per-cluster union of active channels `⋃_{b ∈ C_g} M_b`. -/
def clusterUnion {B I : ℕ} (M : Fin B → Finset (Fin I)) (C_g : Finset (Fin B)) : Finset (Fin I) :=
  C_g.biUnion M

/-- Per-cluster cold union of active channels outside `S_hot`: `⋃_{b ∈ C_g} (M_b \ S_hot)`. -/
def clusterColdUnion {B I : ℕ} (M : Fin B → Finset (Fin I)) (C_g : Finset (Fin B))
    (S_hot : Finset (Fin I)) : Finset (Fin I) :=
  C_g.biUnion (fun b => M b \ S_hot)

/-- Batch-wide active union fraction `U(B) = |⋃_b M_b| / I`. -/
noncomputable def batchUnionFrac {B I : ℕ} (M : Fin B → Finset (Fin I)) : ℝ :=
  ((activeBatchUnion M).card : ℝ) / (I : ℝ)

/-- Mean per-token active channel density `p̄ = (1 / (B * I)) ∑_b |M_b|`. -/
noncomputable def meanActiveDensity {B I : ℕ} (M : Fin B → Finset (Fin I)) : ℝ :=
  (∑ b : Fin B, ((M b).card : ℝ)) / ((B : ℝ) * (I : ℝ))

/-- Cluster union fraction `u_g = |⋃_{b ∈ C_g} M_b| / I`. -/
noncomputable def clusterUnionFrac {B I : ℕ} (M : Fin B → Finset (Fin I))
    (C_g : Finset (Fin B)) : ℝ :=
  ((clusterUnion M C_g).card : ℝ) / (I : ℝ)

/-- Cluster cold union fraction `u_g^cold = |⋃_{b ∈ C_g} (M_b \ S_hot)| / I`. -/
noncomputable def clusterColdFrac {B I : ℕ} (M : Fin B → Finset (Fin I))
    (C_g : Finset (Fin B)) (S_hot : Finset (Fin I)) : ℝ :=
  ((clusterColdUnion M C_g S_hot).card : ℝ) / (I : ℝ)

/-- Shared-hot channel fraction `h = |S_hot| / I`. -/
noncomputable def hotFrac {I : ℕ} (S_hot : Finset (Fin I)) : ℝ :=
  (S_hot.card : ℝ) / (I : ℝ)

/-- Normalized dense `down_proj` wall-time `T_dense(B̃, M_ridge) = max(1, B̃ / M_ridge)`. -/
noncomputable def tDense (B_tilde M_ridge : ℝ) : ℝ :=
  max 1 (B_tilde / M_ridge)

/-- Plain clustered sparse GEMM time `∑_g u_g * max(1, b̃_g / M_ridge)`. -/
noncomputable def tPlain {B G I : ℕ} (M : Fin B → Finset (Fin I))
    (C : Fin G → Finset (Fin B)) (b_tilde : Fin G → ℝ) (M_ridge : ℝ) : ℝ :=
  ∑ g : Fin G, clusterUnionFrac M (C g) * max 1 (b_tilde g / M_ridge)

/-- Serialized `S_hot` + `G` cold cluster GEMMs wall-time. -/
noncomputable def tSerial {B G I : ℕ} (M : Fin B → Finset (Fin I))
    (C : Fin G → Finset (Fin B)) (S_hot : Finset (Fin I))
    (B_tilde : ℝ) (b_tilde : Fin G → ℝ) (M_ridge : ℝ) : ℝ :=
  hotFrac S_hot * max 1 (B_tilde / M_ridge) +
    ∑ g : Fin G, clusterColdFrac M (C g) S_hot * max 1 (b_tilde g / M_ridge)

/-- Globally overlapped DRAM/compute roofline lower-bound time `T_global(P, S_hot)`. -/
noncomputable def tGlobal {B G I : ℕ} (M : Fin B → Finset (Fin I))
    (C : Fin G → Finset (Fin B)) (S_hot : Finset (Fin I))
    (B_tilde : ℝ) (b_tilde : Fin G → ℝ) (M_ridge : ℝ) : ℝ :=
  max (hotFrac S_hot + ∑ g : Fin G, clusterColdFrac M (C g) S_hot)
      ((B_tilde * hotFrac S_hot + ∑ g : Fin G, b_tilde g * clusterColdFrac M (C g) S_hot) / M_ridge)

/-- Plain clustered `down_proj` speedup `T_dense / T_plain`. -/
noncomputable def sDownPlain {B G I : ℕ} (M : Fin B → Finset (Fin I))
    (C : Fin G → Finset (Fin B)) (B_tilde : ℝ) (b_tilde : Fin G → ℝ) (M_ridge : ℝ) : ℝ :=
  tDense B_tilde M_ridge / tPlain M C b_tilde M_ridge

/-- Globally overlapped `down_proj` speedup `T_dense / T_global`. -/
noncomputable def sDownGlobal {B G I : ℕ} (M : Fin B → Finset (Fin I))
    (C : Fin G → Finset (Fin B)) (S_hot : Finset (Fin I))
    (B_tilde : ℝ) (b_tilde : Fin G → ℝ) (M_ridge : ℝ) : ℝ :=
  tDense B_tilde M_ridge / tGlobal M C S_hot B_tilde b_tilde M_ridge

/-! ### 2. Target 5B-alg: BWT / `Ψ` Run Counts & Fibonacci-Word BPE Encodings -/

/-- Cyclic rotation of `S : Fin (n + 1) → α` starting at index `p`. -/
def cyclicRot {n : ℕ} {α : Type*} (S : Fin (n + 1) → α) (p : Fin (n + 1)) : List α :=
  List.ofFn (fun t : Fin (n + 1) => S (p + t))

/-- Sentinel-terminated string predicate: the final symbol is strictly smaller than all others. -/
def HasUniqueMinSentinel {n : ℕ} {α : Type*} [LinearOrder α] (S : Fin (n + 1) → α) : Prop :=
  ∀ i : Fin (n + 1), i ≠ Fin.last n → S (Fin.last n) < S i

/-- Suffix array predicate: `SA` sorts all cyclic rotations in strictly increasing lex order. -/
def IsSuffixArray {n : ℕ} {α : Type*} [LinearOrder α] (S : Fin (n + 1) → α)
    (SA : Equiv.Perm (Fin (n + 1))) : Prop :=
  StrictMono (fun r : Fin (n + 1) => cyclicRot S (SA r))

/-- First column `F[r] = S[SA[r]]` of the sorted cyclic-rotation matrix. -/
def bwtFirst {n : ℕ} {α : Type*} (S : Fin (n + 1) → α)
    (SA : Equiv.Perm (Fin (n + 1))) (r : Fin (n + 1)) : α :=
  S (SA r)

/-- Last column `BWT[r] = S[(SA[r] - 1) mod (n + 1)]`. -/
def bwtLast {n : ℕ} {α : Type*} (S : Fin (n + 1) → α)
    (SA : Equiv.Perm (Fin (n + 1))) (r : Fin (n + 1)) : α :=
  S (SA r - 1)

/-- Exact `Ψ` permutation `Ψ(r) = SA⁻¹(SA(r) + 1)` on `Fin (n + 1)`. -/
def psiFunc {n : ℕ} (SA : Equiv.Perm (Fin (n + 1))) : Equiv.Perm (Fin (n + 1)) :=
  SA.trans ((Equiv.addRight (1 : Fin (n + 1))).trans SA.symm)

/-- Exact `LF` permutation `LF(r) = SA⁻¹(SA(r) - 1)`, the inverse of `Ψ`. -/
def lfFunc {n : ℕ} (SA : Equiv.Perm (Fin (n + 1))) : Equiv.Perm (Fin (n + 1)) :=
  (psiFunc SA).symm

/-- Number of equal-character BWT run continuations `BWT[r] = BWT[r + 1]`. -/
def bwtContinuationCount {n : ℕ} {α : Type*} [DecidableEq α] (S : Fin (n + 1) → α)
    (SA : Equiv.Perm (Fin (n + 1))) : ℕ :=
  (Finset.univ.filter (fun r : Fin n => bwtLast S SA r.castSucc = bwtLast S SA r.succ)).card

/-- Number of symbol-bounded unit-step `Ψ` run continuations `F[i] = F[i+1] ∧ Ψ(i+1) = Ψ(i) + 1`. -/
def psiContinuationCount {n : ℕ} {α : Type*} [DecidableEq α] (S : Fin (n + 1) → α)
    (SA : Equiv.Perm (Fin (n + 1))) : ℕ :=
  (Finset.univ.filter (fun i : Fin n =>
    bwtFirst S SA i.castSucc = bwtFirst S SA i.succ ∧
      (psiFunc SA i.succ).val = (psiFunc SA i.castSucc).val + 1)).card

/-- Exact number of BWT runs `r_BWT(S) = 1 + #{r < n | BWT[r] ≠ BWT[r + 1]}`. -/
def rBWT {n : ℕ} {α : Type*} [DecidableEq α] (S : Fin (n + 1) → α)
    (SA : Equiv.Perm (Fin (n + 1))) : ℕ :=
  1 + (Finset.univ.filter (fun r : Fin n => bwtLast S SA r.castSucc ≠ bwtLast S SA r.succ)).card

/-- Exact number of symbol-bounded unit-step `Ψ`-runs `r_Ψ(S)`. -/
def rPsi {n : ℕ} {α : Type*} [DecidableEq α] (S : Fin (n + 1) → α)
    (SA : Equiv.Perm (Fin (n + 1))) : ℕ :=
  1 + (Finset.univ.filter (fun i : Fin n =>
    ¬ (bwtFirst S SA i.castSucc = bwtFirst S SA i.succ ∧
       (psiFunc SA i.succ).val = (psiFunc SA i.castSucc).val + 1))).card

/-- Append sentinel `0` (`$`) at the end of a positive-symbol word `w : List ℕ`. -/
def withSentinel (w : List ℕ) (i : Fin (w.length + 1)) : ℕ :=
  if h : i.val < w.length then w[i.val] else 0

/-- Fibonacci words over `{a = 1, b = 2}`: `F_0 = [1]`, `F_1 = [1, 2]`, `F_{k+2} = F_{k+1} ++ F_k`. -/
def fibWord : ℕ → List ℕ
  | 0 => [1]
  | 1 => [1, 2]
  | k + 2 => fibWord (k + 1) ++ fibWord k

/-- Greedy left-to-right single BPE pair merge `(x, y) ↦ merged`. -/
def mergePair (x y merged : ℕ) : List ℕ → List ℕ
  | [] => []
  | [c] => [c]
  | c₁ :: c₂ :: rest =>
      if c₁ = x ∧ c₂ = y then merged :: mergePair x y merged rest
      else c₁ :: mergePair x y merged (c₂ :: rest)

/-- Relabel single-merge `{a=1, b=2, aa=3}` into UTF-8 lexicographic order `{a=1, aa=2, b=3}`. -/
def bpeSingleUtf8Lex (w : List ℕ) : List ℕ :=
  w.map (fun c => if c = 2 then 3 else if c = 3 then 2 else c)

/-- 4-merge frequency-driven BPE on Fibonacci words in BPE merge-rank ID order:
    `("b","a")->3`, `("a","ba")->4`, `("aba","ba")->5`, `("aba","ababa")->6`. -/
def bpe4MergeRank (w : List ℕ) : List ℕ :=
  mergePair 4 5 6 (mergePair 4 3 5 (mergePair 1 3 4 (mergePair 2 1 3 w)))

/-- Relabel 4-merge BPE tokens `{ababa=5, abaababa=6}` into UTF-8 lex order (`abaababa < ababa`; exact on `{5, 6}` images for `k ≥ 6`). -/
def bpe4Utf8Lex (w : List ℕ) : List ℕ :=
  (bpe4MergeRank w).map (fun c => if c = 5 then 6 else if c = 6 then 5 else c)

/-! ### 3. Target 5C-alg: Batch-Union Screening Collapse & IVF Floor -/

/-- Expected batch-union fraction `f_union(f, B) = 1 - (1 - f)^B`. -/
def fUnion (f : ℝ) (B : ℕ) : ℝ :=
  1 - (1 - f) ^ B

/-- Batch-amortized IVF byte-read cost per token `(C_cent + f_union(f_probe, B) * W_full) / B`. -/
noncomputable def ivfAmortizedBytes (c_cent w_full f_probe : ℝ) (B : ℕ) : ℝ :=
  (c_cent + fUnion f_probe B * w_full) / (B : ℝ)

/-- Closed-form Shannon isotropic Gaussian RD expression `ρ_max² = 1 - K_c^{-2 / D_eff}` (monotonicity/range proved; RD derivation external). -/
noncomputable def shannonIvfRhoSqMax (K_c : ℕ) (D_eff : ℝ) : ℝ :=
  1 - (K_c : ℝ) ^ (-(2 : ℝ) / D_eff)
