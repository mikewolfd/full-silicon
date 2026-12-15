/-
  SparsityBPESpec.lean
  ====================
  Frozen challenge signatures for Wave 2 Open-Math Clusters 5 & 6
  (ticket `fs-ohy7`, Suite 2: Dense Sparsity Roofline & BPE/MIPS Barriers):
    - Target 6A: Idealized zero-overhead dense sparsity roofline, Amdahl gates,
      and topic-capacity bundle (6 theorems; empirical `U = 1` M4 Pro / M5 Max gates)
    - Target 5B-alg: Exact symbol-bounded `r_Ψ = r_BWT` identity, all-`m` inductive
      `2m + 2 ≤ r_Ψ(merge_aa(F_{2m})$)` bound, and 12 exact witnesses (5 theorems)
    - Target 5C-alg: Independent batch-union collapse, convexity/exponential lower
      bound, `B = 16` IVF floor, and `shannonIvfRhoSqMax` monotonicity (3 theorems)

  Matches `SparsityBPEProofs.lean` declaration-for-declaration up to `:=`.
-/

import SparsityBPEDefs

open scoped BigOperators

/-! ### Group 1: Target 6A — Dense Activation Sparsity Roofline & Amdahl Bundle (`B > 0`) -/

theorem thm_6a_amdahl_requirement (f_down s_down s_target : ℝ)
    (hf0 : 0 < f_down) (hf1 : f_down ≤ 1) (hs0 : 0 < s_down)
    (ht1 : 1 < s_target) (hfeas : 1 - 1 / s_target < f_down) :
    s_target ≤ amdahlE2E f_down s_down ↔ amdahlReqDown f_down s_target ≤ s_down := by sorry

theorem thm_6a_gemma4_qwen35_amdahl_gates (s_down : ℝ) (hs0 : 0 < s_down) :
    amdahlReqDown (269 / 1000 : ℝ) (115 / 100 : ℝ) = (6187 / 3187 : ℝ) ∧
    ((115 / 100 : ℝ) ≤ amdahlE2E (269 / 1000 : ℝ) s_down ↔ (6187 / 3187 : ℝ) ≤ s_down) ∧
    amdahlReqDown (189 / 1000 : ℝ) (115 / 100 : ℝ) = (1449 / 449 : ℝ) ∧
    ((115 / 100 : ℝ) ≤ amdahlE2E (189 / 1000 : ℝ) s_down ↔ (1449 / 449 : ℝ) ≤ s_down) := by sorry

theorem thm_6a_dram_subadditivity_wall {B G I : ℕ}
    (M : Fin B → Finset (Fin I)) (C : Fin G → Finset (Fin B))
    (hcov : ∀ b : Fin B, ∃ g : Fin G, b ∈ C g)
    (S_hot : Finset (Fin I)) :
    (activeBatchUnion M).card ≤
      S_hot.card + ∑ g : Fin G, (clusterColdUnion M (C g) S_hot).card ∧
    (∑ b : Fin B, (M b).card) ≤
      B * S_hot.card + ∑ g : Fin G, (C g).card * (clusterColdUnion M (C g) S_hot).card ∧
    (0 < B → 0 < I → meanActiveDensity M ≤ batchUnionFrac M) := by sorry

theorem thm_6a_balanced_cluster_roofline_hierarchy {B G I : ℕ}
    (hB : 0 < B) (hG : 0 < G) (hI : 0 < I)
    (M : Fin B → Finset (Fin I)) (hne : ∃ b : Fin B, (M b).Nonempty)
    (C : Fin G → Finset (Fin B)) (hcov : ∀ b : Fin B, ∃ g : Fin G, b ∈ C g)
    (M_ridge B_tilde : ℝ) (hMr : 0 < M_ridge) (hBt : (B : ℝ) ≤ B_tilde)
    (b_tilde : Fin G → ℝ) (hbt : ∀ g : Fin G, ((C g).card : ℝ) ≤ b_tilde g) :
    (∀ S_hot : Finset (Fin I),
      tGlobal M C S_hot B_tilde b_tilde M_ridge ≤ tSerial M C S_hot B_tilde b_tilde M_ridge ∧
      batchUnionFrac M ≤ tGlobal M C S_hot B_tilde b_tilde M_ridge ∧
      (B : ℝ) * meanActiveDensity M / M_ridge ≤ tGlobal M C S_hot B_tilde b_tilde M_ridge ∧
      sDownGlobal M C S_hot B_tilde b_tilde M_ridge ≤
        min (tDense B_tilde M_ridge / batchUnionFrac M)
            (tDense B_tilde M_ridge / ((B : ℝ) * meanActiveDensity M / M_ridge)) ∧
      sDownGlobal M C S_hot (B : ℝ) b_tilde M_ridge ≤
        min (max 1 ((B : ℝ) / M_ridge) / batchUnionFrac M) (1 / meanActiveDensity M)) ∧
    (∀ b_const : ℝ, (∀ g : Fin G, b_tilde g = b_const) →
      tPlain M C b_tilde M_ridge = tGlobal M C ∅ B_tilde b_tilde M_ridge ∧
      tPlain M C b_tilde M_ridge =
        (G : ℝ) * ((∑ g : Fin G, clusterUnionFrac M (C g)) / (G : ℝ)) *
          max 1 (b_const / M_ridge) ∧
      ∀ S_hot_opt : Finset (Fin I),
        tGlobal M C S_hot_opt (B : ℝ) b_tilde M_ridge ≤
          tGlobal M C ∅ (B : ℝ) b_tilde M_ridge →
        sDownPlain M C (B : ℝ) b_tilde M_ridge ≤
          sDownGlobal M C S_hot_opt (B : ℝ) b_tilde M_ridge ∧
        sDownGlobal M C S_hot_opt (B : ℝ) b_tilde M_ridge ≤
          min (max 1 ((B : ℝ) / M_ridge) / batchUnionFrac M) (1 / meanActiveDensity M)) := by sorry

theorem thm_6a_mixed_topic_threshold_and_m5_max_impossibility
    (B M_ridge U S_down S_req : ℝ)
    (hMr : 0 < M_ridge) (hSreq : 1 < S_req) :
    (U = 1 → S_down ≤ max 1 (B / M_ridge) / U → S_req ≤ S_down → S_req * M_ridge ≤ B) ∧
    ((128 : ℝ) / 66 < (6187 / 3187 : ℝ)) ∧
    (0 < S_down → B ≤ 128 → S_down ≤ max 1 (B / 66) →
      S_down < (6187 / 3187 : ℝ) ∧ amdahlE2E (269 / 1000 : ℝ) S_down < (115 / 100 : ℝ)) ∧
    (0 < S_down → B ≤ 32 → S_down ≤ max 1 (B / (227 / 10 : ℝ)) →
      S_down < (6187 / 3187 : ℝ) ∧ amdahlE2E (269 / 1000 : ℝ) S_down < (115 / 100 : ℝ)) := by sorry

theorem thm_6a_pigeonhole_topic_capacity {I K : ℕ}
    (hI : 0 < I) (hK : 0 < K)
    (S_core : Finset (Fin I)) (P : Fin K → Finset (Fin I))
    (hdisjP : Pairwise fun k₁ k₂ => Disjoint (P k₁) (P k₂))
    (hdisjCore : ∀ k : Fin K, Disjoint (P k) S_core)
    (q : Fin K → Fin I → ℝ)
    (hq0 : ∀ k i, 0 ≤ q k i) (hq1 : ∀ k i, q k i ≤ 1)
    (hsupp : ∀ k i, i ∉ S_core ∪ P k → q k i = 0)
    (p_bar ω : ℝ) (hω : ω = (S_core.card : ℝ) / (I : ℝ))
    (hmean : ∀ k : Fin K, p_bar ≤ (∑ i : Fin I, q k i) / (I : ℝ)) :
    p_bar ≤ ω + (1 - ω) / (K : ℝ) ∧
    (ω < p_bar → (K : ℝ) ≤ (1 - ω) / (p_bar - ω)) := by sorry

/-! ### Group 2: Target 5B-alg — Symbol-Bounded BWT / `Ψ` Run Identity & Fibonacci BPE Growth -/

theorem thm_5b_sentinel_unique_suffix_array {n : ℕ} {α : Type*} [LinearOrder α]
    (S : Fin (n + 1) → α) (hsent : HasUniqueMinSentinel S) :
    ∃! SA : Equiv.Perm (Fin (n + 1)), IsSuffixArray S SA := by sorry

theorem thm_5b_r_psi_eq_r_bwt {n : ℕ} {α : Type*} [LinearOrder α]
    (S : Fin (n + 1) → α) (SA : Equiv.Perm (Fin (n + 1))) (hSA : IsSuffixArray S SA) :
    rPsi S SA = rBWT S SA ∧
    psiContinuationCount S SA = bwtContinuationCount S SA ∧
    rPsi S SA + psiContinuationCount S SA = n + 1 ∧
    rBWT S SA + bwtContinuationCount S SA = n + 1 := by sorry

theorem thm_5b_alternating_chain_lower_bound {n k : ℕ} {α : Type*} [LinearOrder α]
    (S : Fin (n + 1) → α) (SA : Equiv.Perm (Fin (n + 1))) (hSA : IsSuffixArray S SA)
    (p : Fin (k + 1) → Fin (n + 1))
    (hinc : StrictMono (fun j : Fin (k + 1) => cyclicRot S (p j)))
    (halt : ∀ j : Fin k, S (p j.castSucc - 1) ≠ S (p j.succ - 1)) :
    k + 1 ≤ rBWT S SA ∧ k + 1 ≤ rPsi S SA := by sorry

theorem thm_5b_fibonacci_bpe_omega_m_growth (m : ℕ) (hm : 1 ≤ m) :
    HasUniqueMinSentinel (withSentinel (mergePair 1 1 3 (fibWord (2 * m)))) ∧
    (∀ SA : Equiv.Perm (Fin ((mergePair 1 1 3 (fibWord (2 * m))).length + 1)),
      IsSuffixArray (withSentinel (mergePair 1 1 3 (fibWord (2 * m)))) SA →
      2 * m + 2 ≤ rPsi (withSentinel (mergePair 1 1 3 (fibWord (2 * m)))) SA) := by sorry

theorem thm_5b_fibonacci_bpe_exact_witnesses :
    (∃ SA, IsSuffixArray (withSentinel (fibWord 4)) SA ∧
      rPsi (withSentinel (fibWord 4)) SA = 4) ∧
    (∃ SA, IsSuffixArray (withSentinel (fibWord 6)) SA ∧
      rPsi (withSentinel (fibWord 6)) SA = 4) ∧
    (∃ SA, IsSuffixArray (withSentinel (fibWord 8)) SA ∧
      rPsi (withSentinel (fibWord 8)) SA = 4) ∧
    (∃ SA, IsSuffixArray (withSentinel (mergePair 1 1 3 (fibWord 4))) SA ∧
      rPsi (withSentinel (mergePair 1 1 3 (fibWord 4))) SA = 7) ∧
    (∃ SA, IsSuffixArray (withSentinel (mergePair 1 1 3 (fibWord 6))) SA ∧
      rPsi (withSentinel (mergePair 1 1 3 (fibWord 6))) SA = 10) ∧
    (∃ SA, IsSuffixArray (withSentinel (mergePair 1 1 3 (fibWord 8))) SA ∧
      rPsi (withSentinel (mergePair 1 1 3 (fibWord 8))) SA = 12) ∧
    (∃ SA, IsSuffixArray (withSentinel (bpeSingleUtf8Lex (mergePair 1 1 3 (fibWord 6)))) SA ∧
      rPsi (withSentinel (bpeSingleUtf8Lex (mergePair 1 1 3 (fibWord 6)))) SA = 9) ∧
    (∃ SA, IsSuffixArray (withSentinel (bpeSingleUtf8Lex (mergePair 1 1 3 (fibWord 8)))) SA ∧
      rPsi (withSentinel (bpeSingleUtf8Lex (mergePair 1 1 3 (fibWord 8)))) SA = 11) ∧
    (∃ SA, IsSuffixArray (withSentinel (bpe4MergeRank (fibWord 8))) SA ∧
      rPsi (withSentinel (bpe4MergeRank (fibWord 8))) SA = 6) ∧
    (∃ SA, IsSuffixArray (withSentinel (bpe4Utf8Lex (fibWord 8))) SA ∧
      rPsi (withSentinel (bpe4Utf8Lex (fibWord 8))) SA = 4) ∧
    (∃ SA, IsSuffixArray (withSentinel (bpe4MergeRank (fibWord 10))) SA ∧
      rPsi (withSentinel (bpe4MergeRank (fibWord 10))) SA = 8) ∧
    (∃ SA, IsSuffixArray (withSentinel (bpe4Utf8Lex (fibWord 10))) SA ∧
      rPsi (withSentinel (bpe4Utf8Lex (fibWord 10))) SA = 4) := by sorry

/-! ### Group 3: Target 5C-alg — Batch-Union Screening Collapse & Exact Monotonicity -/

theorem thm_5c_batch_union_monotonicity_and_bounds :
    (∀ f : ℝ, 0 ≤ f → f ≤ 1 → ∀ B : ℕ, 0 ≤ fUnion f B ∧ fUnion f B ≤ 1) ∧
    (∀ f : ℝ, 0 ≤ f → f ≤ 1 → ∀ B₁ B₂ : ℕ, B₁ ≤ B₂ → fUnion f B₁ ≤ fUnion f B₂) ∧
    (∀ f : ℝ, 0 < f → f < 1 → ∀ B₁ B₂ : ℕ, B₁ < B₂ → fUnion f B₁ < fUnion f B₂) ∧
    (∀ f₁ f₂ : ℝ, 0 ≤ f₁ → f₁ ≤ f₂ → f₂ ≤ 1 → ∀ B : ℕ, fUnion f₁ B ≤ fUnion f₂ B) ∧
    (∀ f₁ f₂ : ℝ, 0 ≤ f₁ → f₁ < f₂ → f₂ ≤ 1 → ∀ B : ℕ, 1 ≤ B → fUnion f₁ B < fUnion f₂ B) ∧
    (∀ f : ℝ, 0 ≤ f → f ≤ 1 → ∀ B : ℕ, fUnion f B ≤ (B : ℝ) * f) ∧
    (∀ f : ℝ, ∀ B₁ B₂ : ℕ, 1 - fUnion f (B₁ + B₂) = (1 - fUnion f B₁) * (1 - fUnion f B₂)) := by sorry

theorem thm_5c_batch_union_convexity_and_exp_lower_bound :
    (∀ B : ℕ, ConvexOn ℝ (Set.Icc (0 : ℝ) 1) (fun f => (1 - f) ^ B) ∧
      ConcaveOn ℝ (Set.Icc (0 : ℝ) 1) (fun f => fUnion f B)) ∧
    (∀ f : ℝ, 0 ≤ f → f ≤ 1 → ∀ B : ℕ,
      fUnion f (B + 2) - fUnion f (B + 1) ≤ fUnion f (B + 1) - fUnion f B) ∧
    (∀ f : ℝ, 0 ≤ f → f ≤ 1 → ∀ B : ℕ, 1 - Real.exp (-(B : ℝ) * f) ≤ fUnion f B) := by sorry

theorem thm_5c_batch16_collapse_and_ivf_floor :
    (∀ f : ℝ, (1 / 2 : ℝ) ≤ f → f ≤ 1 →
      (65535 / 65536 : ℝ) ≤ fUnion f 16 ∧ (99998 / 100000 : ℝ) < fUnion f 16) ∧
    (∀ f : ℝ, (1 / 4 : ℝ) ≤ f → f ≤ 1 →
      1 - (3 / 4 : ℝ) ^ 16 ≤ fUnion f 16 ∧ (9899 / 10000 : ℝ) < fUnion f 16) ∧
    (∀ c_cent w_full f_probe : ℝ, 0 ≤ c_cent → 0 < w_full → (1 / 2 : ℝ) ≤ f_probe → f_probe ≤ 1 →
      (65535 / 65536 : ℝ) * (w_full / 16) ≤ ivfAmortizedBytes c_cent w_full f_probe 16) ∧
    (∀ K_c : ℕ, 1 ≤ K_c → ∀ D₁ D₂ : ℝ, 0 < D₁ → D₁ ≤ D₂ →
      0 ≤ shannonIvfRhoSqMax K_c D₂ ∧
      shannonIvfRhoSqMax K_c D₂ ≤ shannonIvfRhoSqMax K_c D₁ ∧
      shannonIvfRhoSqMax K_c D₁ < 1) := by sorry
