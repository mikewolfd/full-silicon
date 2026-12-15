/-
  KVMemorySpec.lean
  =================
  Frozen challenge signatures for Wave 2 Lean 4 Formalization Suite 1
  (Open-Math Clusters 4 & 5 — KV & Memory Barriers, ticket `fs-ohy7`):
    - Group 1 (`4B`): Half-Bit KV Distractor-Floor Impossibility, 2-tier rate
      impossibility, closed-form integer-tier corollaries + sub-half-bit
      sharpness escape, and linear-value / KL / MGF salience thresholds.
    - Group 2 (`4A-det`): Exact all-orders `1/Z + ψ(δ)` softmax identity &
      Jensen denominator bound, attention-output decomposition & weighted
      spectral-`χ²` bound, `χ²` box-duality inequality, and uniform Kantorovich
      `sinh²(η)` corollary + exact 2-point attainment.
    - Group 3 (`4C-2`): Causal pre-query hybrid memory zero-error counting
      converse, finite-alphabet Fano converse, and constructive query-first
      counterexample (`B_kv = 0, B_rec = b, P_e = 0` for all `m ≥ 1`).
    - Group 4 (`5A-alg`): Euclidean Lance–Williams Ward identity & greedy
      sequence monotonicity, RAHT AC basis orthonormality / Ward-energy /
      exact support & 0-pre-echo theorem, Ky Fan maximum principle, discrete
      Shannon entropy / binary-KL effective-rank wall, and 2-tier `f_crit`.

  Matches `KVMemoryProofs.lean` declaration-for-declaration up to `:=`.
-/

import KVMemoryDefs

open scoped BigOperators

/-! ### Group 1: Cluster 4B — Half-Bit KV Distractor-Floor Impossibility & Linear/KL Thresholds -/

theorem thm_4b_half_bit_variance_impossibility
    (σ_bar b_lo b_bar σ_hi σ_lo : ℝ)
    (hσ_bar : 0 < σ_bar) (hσ_hi : 0 ≤ σ_hi)
    (hσ_lo : σ_lo = (2 : ℝ) ^ (b_bar - b_lo) * σ_bar)
    (hgap : (1 / 2 : ℝ) ≤ b_bar - b_lo) :
    2 * σ_bar ^ 2 ≤ σ_lo ^ 2 ∧
    2 * σ_bar ^ 2 ≤ σ_hi ^ 2 + σ_lo ^ 2 ∧
    (0 < σ_hi → 2 * σ_bar ^ 2 < σ_hi ^ 2 + σ_lo ^ 2) ∧
    ((1 / 2 : ℝ) < b_bar - b_lo → 2 * σ_bar ^ 2 < σ_hi ^ 2 + σ_lo ^ 2) ∧
    (σ_hi = 0 ∧ b_bar - b_lo = (1 / 2 : ℝ) → 2 * σ_bar ^ 2 = σ_hi ^ 2 + σ_lo ^ 2) ∧
    (∀ Δ : ℝ, 0 < Δ → (0 < σ_hi ∨ (1 / 2 : ℝ) < b_bar - b_lo) →
      Δ / Real.sqrt (σ_hi ^ 2 + σ_lo ^ 2) < Δ / (Real.sqrt 2 * σ_bar)) := by sorry

theorem thm_4b_two_tier_rate_impossibility
    (σ0 b_lo b_hi ρ b_bar : ℝ)
    (hσ0 : 0 < σ0)
    (hb_bar : b_bar = ρ * b_hi + (1 - ρ) * b_lo)
    (hgap : (1 / 2 : ℝ) ≤ ρ * (b_hi - b_lo)) :
    b_bar - b_lo = ρ * (b_hi - b_lo) ∧
    quantSigma σ0 b_lo = (2 : ℝ) ^ (b_bar - b_lo) * quantSigma σ0 b_bar ∧
    2 * (quantSigma σ0 b_bar) ^ 2 ≤ (quantSigma σ0 b_lo) ^ 2 ∧
    2 * (quantSigma σ0 b_bar) ^ 2 <
      (quantSigma σ0 b_hi) ^ 2 + (quantSigma σ0 b_lo) ^ 2 := by sorry

theorem thm_4b_integer_tier_corollaries (σ0 : ℝ) (hσ0 : 0 < σ0) :
    ((1 / 4 : ℝ) * 6 + (1 - 1 / 4 : ℝ) * 3 = (15 / 4 : ℝ) ∧
     2 * (quantSigma σ0 (15 / 4)) ^ 2 < (quantSigma σ0 3) ^ 2 ∧
     2 * (quantSigma σ0 (15 / 4)) ^ 2 <
       (quantSigma σ0 6) ^ 2 + (quantSigma σ0 3) ^ 2) ∧
    ((1 / 5 : ℝ) * 8 + (1 - 1 / 5 : ℝ) * 3 = 4 ∧
     (quantSigma σ0 3) ^ 2 = 4 * (quantSigma σ0 4) ^ 2 ∧
     (quantSigma σ0 8) ^ 2 + (quantSigma σ0 3) ^ 2 =
       (1025 / 256 : ℝ) * (quantSigma σ0 4) ^ 2 ∧
     2 * (quantSigma σ0 4) ^ 2 <
       (quantSigma σ0 8) ^ 2 + (quantSigma σ0 3) ^ 2) ∧
    ((1 / 4 : ℝ) * 5 + (1 - 1 / 4 : ℝ) * 3 = (7 / 2 : ℝ) ∧
     (quantSigma σ0 3) ^ 2 = 2 * (quantSigma σ0 (7 / 2)) ^ 2 ∧
     (quantSigma σ0 5) ^ 2 + (quantSigma σ0 3) ^ 2 =
       (17 / 8 : ℝ) * (quantSigma σ0 (7 / 2)) ^ 2 ∧
     2 * (quantSigma σ0 (7 / 2)) ^ 2 <
       (quantSigma σ0 5) ^ 2 + (quantSigma σ0 3) ^ 2) ∧
    ((1 / 10 : ℝ) * 6 + (1 - 1 / 10 : ℝ) * (15 / 4 : ℝ) = (159 / 40 : ℝ) ∧
     (quantSigma σ0 6) ^ 2 + (quantSigma σ0 (15 / 4)) ^ 2 <
       2 * (quantSigma σ0 (159 / 40)) ^ 2) := by sorry

theorem thm_4b_linear_kl_escape_threshold
    (σ0 b_lo b_hi ρ b_bar : ℝ)
    (hσ0 : 0 < σ0) (hb : b_lo < b_hi)
    (hρ0 : 0 < ρ) (hρ1 : ρ < 1)
    (hb_bar : b_bar = ρ * b_hi + (1 - ρ) * b_lo) :
    0 < rKLThreshold b_lo b_bar b_hi ∧
    rKLThreshold b_lo b_bar b_hi < 1 ∧
    ρ < rKLThreshold b_lo b_bar b_hi ∧
    rKLThreshold b_lo b_bar b_hi <
      rMGFThreshold (quantSigma σ0 b_lo) (quantSigma σ0 b_bar) (quantSigma σ0 b_hi) ∧
    rMGFThreshold (quantSigma σ0 b_lo) (quantSigma σ0 b_bar) (quantSigma σ0 b_hi) < 1 ∧
    (∀ r : ℝ,
      r * (quantSigma σ0 b_hi) ^ 2 + (1 - r) * (quantSigma σ0 b_lo) ^ 2 <
        (quantSigma σ0 b_bar) ^ 2 ↔
      rKLThreshold b_lo b_bar b_hi < r) ∧
    (∀ r : ℝ,
      r * Real.exp ((quantSigma σ0 b_hi) ^ 2 / 2) +
        (1 - r) * Real.exp ((quantSigma σ0 b_lo) ^ 2 / 2) <
        Real.exp ((quantSigma σ0 b_bar) ^ 2 / 2) ↔
      rMGFThreshold (quantSigma σ0 b_lo) (quantSigma σ0 b_bar) (quantSigma σ0 b_hi) < r) := by sorry

/-! ### Group 2: Cluster 4A-det — Softmax `1/Z + ψ(δ)` Identity & `χ²` Box-Duality -/

theorem thm_4a_softmax_tilt_bridge {L : ℕ} (hL : 0 < L) (z_hat δ : Fin L → ℝ) :
    isPosProbDist (softmaxVec z_hat) ∧
    (∀ i : Fin L, softmaxVec (fun j => z_hat j + δ j) i = tiltedProb (softmaxVec z_hat) δ i) := by sorry

theorem thm_4a_softmax_psi_identity_and_jensen {L D : ℕ}
    (a_hat δ : Fin L → ℝ) (Vc : Fin L → Fin D → ℝ)
    (ha : isProbDist a_hat)
    (hcenter : ∀ d : Fin D, weightedVecSum a_hat Vc d = 0) :
    (∀ x : ℝ, 0 ≤ softmaxPsi x) ∧
    0 < tiltZ a_hat δ ∧
    Real.exp (∑ i : Fin L, a_hat i * δ i) ≤ tiltZ a_hat δ ∧
    isProbDist (tiltedProb a_hat δ) ∧
    (∀ d : Fin D,
      ∑ i : Fin L, (tiltedProb a_hat δ i - a_hat i) * Vc i d =
        (1 / tiltZ a_hat δ) * (∑ i : Fin L, a_hat i * δ i * Vc i d) +
        (1 / tiltZ a_hat δ) * (∑ i : Fin L, a_hat i * softmaxPsi (δ i) * Vc i d)) := by sorry

theorem thm_4a_output_decomp_and_spectral_chi2 {L D : ℕ}
    (a_hat δ : Fin L → ℝ) (V V_hat : Fin L → Fin D → ℝ)
    (ha : isPosProbDist a_hat)
    (σ_max : ℝ) (hσ_nn : 0 ≤ σ_max)
    (hspec : ∀ u : Fin D → ℝ,
      ∑ i : Fin L, a_hat i *
        (vecInner (fun d => V_hat i d - weightedVecSum a_hat V_hat d) u) ^ 2 ≤
        σ_max ^ 2 * vecSqNorm u) :
    (∀ d : Fin D,
      weightedVecSum a_hat V_hat d - weightedVecSum (tiltedProb a_hat δ) V d =
        (∑ i : Fin L, (a_hat i - tiltedProb a_hat δ i) *
          (V_hat i d - weightedVecSum a_hat V_hat d)) +
        (∑ i : Fin L, tiltedProb a_hat δ i * (V_hat i d - V i d))) ∧
    chi2Div (tiltedProb a_hat δ) a_hat =
      (∑ i : Fin L, a_hat i * (Real.exp (δ i)) ^ 2) / (tiltZ a_hat δ) ^ 2 - 1 ∧
    0 ≤ chi2Div (tiltedProb a_hat δ) a_hat ∧
    vecSqNorm (fun d =>
      ∑ i : Fin L, (a_hat i - tiltedProb a_hat δ i) *
        (V_hat i d - weightedVecSum a_hat V_hat d)) ≤
      σ_max ^ 2 * chi2Div (tiltedProb a_hat δ) a_hat ∧
    Real.sqrt (vecSqNorm (fun d =>
      ∑ i : Fin L, (a_hat i - tiltedProb a_hat δ i) *
        (V_hat i d - weightedVecSum a_hat V_hat d))) ≤
      σ_max * Real.sqrt (chi2Div (tiltedProb a_hat δ) a_hat) := by sorry

theorem thm_4a_chi2_box_duality {L : ℕ}
    (a_hat δ η : Fin L → ℝ) (lam : ℝ)
    (ha : isPosProbDist a_hat)
    (hδ : ∀ i : Fin L, |δ i| ≤ η i)
    (hlam : 0 < lam)
    (hPhi : boxDualPhi a_hat η lam < 0) :
    chi2Div (tiltedProb a_hat δ) a_hat ≤ lam ^ 2 / (-boxDualPhi a_hat η lam) - 1 := by sorry

theorem thm_4a_chi2_uniform_kantorovich {L : ℕ}
    (a_hat δ : Fin L → ℝ) (η0 : ℝ)
    (ha : isPosProbDist a_hat)
    (hδ : ∀ i : Fin L, |δ i| ≤ η0) :
    boxDualPhi a_hat (fun _ => η0) (Real.cosh η0) = -1 ∧
    chi2Div (tiltedProb a_hat δ) a_hat ≤ (Real.sinh η0) ^ 2 ∧
    (∃ (a2 δ2 : Fin 2 → ℝ),
      isPosProbDist a2 ∧
      (∀ i : Fin 2, |δ2 i| ≤ η0) ∧
      chi2Div (tiltedProb a2 δ2) a2 = (Real.sinh η0) ^ 2) := by sorry

/-! ### Group 3: Cluster 4C-2 — Causal-Markov Hybrid Memory Converse & Query-First Counterexample -/

theorem thm_4c2_causal_zero_error_converse (m b B_kv B_rec : ℕ)
    (enc : (Fin m → Fin (2 ^ b)) → Fin (2 ^ B_kv) × Fin (2 ^ B_rec))
    (dec : Fin (2 ^ B_kv) × Fin (2 ^ B_rec) → Fin m → Fin (2 ^ b))
    (hzero : ∀ (X : Fin m → Fin (2 ^ b)) (i : Fin m), dec (enc X) i = X i) :
    m * b ≤ B_kv + B_rec := by sorry

theorem thm_4c2_causal_fano_converse (m b B_kv B_rec : ℕ)
    (hm : 0 < m) (hb : 0 < b)
    (enc : (Fin m → Fin (2 ^ b)) → Fin (2 ^ B_kv) × Fin (2 ^ B_rec))
    (dec : Fin (2 ^ B_kv) × Fin (2 ^ B_rec) → Fin m → Fin (2 ^ b)) :
    0 ≤ avgQueryError enc dec ∧
    avgQueryError enc dec ≤ 1 ∧
    (m : ℝ) * ((b : ℝ) -
      avgQueryError enc dec * (Real.log ((2 ^ b - 1 : ℕ) : ℝ) / Real.log 2) -
      binaryEntropyBits (avgQueryError enc dec)) ≤ (B_kv + B_rec : ℝ) ∧
    (m : ℝ) * ((b : ℝ) * (1 - avgQueryError enc dec) -
      binaryEntropyBits (avgQueryError enc dec)) ≤ (B_kv + B_rec : ℝ) := by sorry

theorem thm_4c2_causal_fano_randomized_converse {R : ℕ} (m b B_kv B_rec : ℕ)
    (hm : 0 < m) (hb : 0 < b)
    (p : Fin R → ℝ) (hp : isProbDist p)
    (enc : Fin R → (Fin m → Fin (2 ^ b)) → Fin (2 ^ B_kv) × Fin (2 ^ B_rec))
    (dec : Fin R → Fin (2 ^ B_kv) × Fin (2 ^ B_rec) → Fin m → Fin (2 ^ b)) :
    (m : ℝ) * ((b : ℝ) -
      (∑ r : Fin R, p r * avgQueryError (enc r) (dec r)) *
        (Real.log ((2 ^ b - 1 : ℕ) : ℝ) / Real.log 2) -
      binaryEntropyBits (∑ r : Fin R, p r * avgQueryError (enc r) (dec r))) ≤
      (B_kv + B_rec : ℝ) ∧
    (m : ℝ) * ((b : ℝ) * (1 - ∑ r : Fin R, p r * avgQueryError (enc r) (dec r)) -
      binaryEntropyBits (∑ r : Fin R, p r * avgQueryError (enc r) (dec r))) ≤
      (B_kv + B_rec : ℝ) := by sorry

theorem thm_4c2_query_first_counterexample (m b : ℕ) (hm : 1 ≤ m) :
    (∀ (q : Fin m) (X : Fin m → Fin (2 ^ b)),
      queryFirstDec (queryFirstEnc q X) = X q) ∧
    queryFirstAvgError m b = 0 ∧
    Fintype.card (Fin (2 ^ 0)) = 2 ^ 0 ∧
    Fintype.card (Fin (2 ^ b)) = 2 ^ b ∧
    (2 ≤ m → 1 ≤ b → 0 + b < m * b) := by sorry

/-! ### Group 4: Cluster 5A-alg — Ward-RAHT Exact 0-Pre-Echo Support & Ky Fan KL Wall -/

theorem thm_5a_lance_williams_ward_monotone {D : ℕ}
    (wA wB wC : ℝ) (μA μB μC : Fin D → ℝ)
    (hwA : 0 < wA) (hwB : 0 < wB) (hwC : 0 < wC) :
    wardDelta (wA + wB) (mergedMean wA μA wB μB) wC μC =
      ((wA + wC) / (wA + wB + wC)) * wardDelta wA μA wC μC +
      ((wB + wC) / (wA + wB + wC)) * wardDelta wB μB wC μC -
      (wC / (wA + wB + wC)) * wardDelta wA μA wB μB ∧
    (wardDelta wA μA wB μB ≤ wardDelta wA μA wC μC →
     wardDelta wA μA wB μB ≤ wardDelta wB μB wC μC →
     wardDelta wA μA wB μB ≤ wardDelta (wA + wB) (mergedMean wA μA wB μB) wC μC) := by sorry

theorem thm_5a_greedy_ward_sequence_monotone {D m : ℕ}
    (size : Fin (m + 1) → ℕ)
    (state : ∀ t : Fin (m + 1), Fin (size t) → WardCluster D)
    (Δ : Fin m → ℝ)
    (hstep : ∀ t : Fin m,
      WardGreedyTransition (state t.castSucc) (state t.succ) (Δ t)) :
    ∀ t₁ t₂ : Fin m, t₁ ≤ t₂ → Δ t₁ ≤ Δ t₂ := by sorry

theorem thm_5a_raht_ac_energy_and_support {n D : ℕ}
    (A B : Finset (Fin n)) (X : Fin n → Fin D → ℝ)
    (hA : A.Nonempty) (hB : B.Nonempty) (hdisj : Disjoint A B) :
    vecSqNorm (rahtAC A B) = 1 ∧
    (∑ i : Fin n, rahtAC A B i) = 0 ∧
    (∑ d : Fin D, (∑ i : Fin n, rahtAC A B i * X i d) ^ 2) =
      wardDelta (A.card : ℝ) (clusterMean X A) (B.card : ℝ) (clusterMean X B) ∧
    (∀ i : Fin n, rahtAC A B i ≠ 0 ↔ i ∈ A ∪ B) := by sorry

theorem thm_5a_raht_ac_pairwise_orthogonal {n : ℕ}
    (A₁ B₁ A₂ B₂ : Finset (Fin n))
    (hA₁ : A₁.Nonempty) (hB₁ : B₁.Nonempty) (hdisj₁ : Disjoint A₁ B₁)
    (hA₂ : A₂.Nonempty) (hB₂ : B₂.Nonempty) (hdisj₂ : Disjoint A₂ B₂)
    (hlaminar : Disjoint (A₁ ∪ B₁) (A₂ ∪ B₂) ∨ A₁ ∪ B₁ ⊆ A₂ ∨ A₁ ∪ B₁ ⊆ B₂) :
    vecInner (rahtAC A₁ B₁) (rahtAC A₂ B₂) = 0 := by sorry

theorem thm_5a_raht_tree_orthonormal_parseval_synthesis {n m D : ℕ}
    (T : ValidRAHTMergeTree n m) (X : Fin n → Fin D → ℝ) :
    n = m + 1 ∧
    isOrthonormalRows (fun t => rahtAC (T.left t) (T.right t)) ∧
    (∀ (i : Fin n) (d : Fin D),
      X i d - clusterMean X Finset.univ d =
        ∑ t : Fin m, rahtAC (T.left t) (T.right t) i *
          (∑ j : Fin n, rahtAC (T.left t) (T.right t) j * X j d)) ∧
    (∀ (k : ℕ) (err : Fin m → Fin D → ℝ) (i : Fin n) (d : Fin D),
      (clusterMean X Finset.univ d +
        ∑ t : Fin m, rahtAC (T.left t) (T.right t) i *
          ((∑ j : Fin n, rahtAC (T.left t) (T.right t) j * X j d) +
            if t.val < m - k then err t d else 0)) - X i d =
        raht1BitLeakage T.left T.right k err i d) ∧
    (∑ t : Fin m, rahtMergeEnergy T X t =
      ∑ i : Fin n, ∑ d : Fin D, (X i d - clusterMean X Finset.univ d) ^ 2) := by sorry

theorem thm_5a_ward_raht_zero_preecho {n m D : ℕ}
    (left right : Fin m → Finset (Fin n))
    (hL : ∀ t : Fin m, (left t).Nonempty)
    (hR : ∀ t : Fin m, (right t).Nonempty)
    (hdisj : ∀ t : Fin m, Disjoint (left t) (right t))
    (E : Fin m → ℝ)
    (hmono : ∀ t₁ t₂ : Fin m, t₁ ≤ t₂ → E t₁ ≤ E t₂)
    (i : Fin n) (firstMerge : Fin m)
    (hfirst_mem : i ∈ left firstMerge ∪ right firstMerge)
    (hfirst_min : ∀ t : Fin m, i ∈ left t ∪ right t → firstMerge ≤ t)
    (k : ℕ) :
    ((∀ t : Fin m, t.val < m - k → rahtAC (left t) (right t) i = 0) ↔
      m - k ≤ firstMerge.val) ∧
    (m - k ≤ firstMerge.val →
      ∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
        raht1BitLeakage left right k err i d = 0) ∧
    (0 < D →
      ((∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
          raht1BitLeakage left right k err i d = 0) ↔
        m - k ≤ firstMerge.val)) ∧
    (∀ t_cut : Fin m, t_cut.val + 1 = m - k →
      E t_cut < E firstMerge →
      (∀ t : Fin m, i ∈ left t ∪ right t → m - k ≤ t.val ∧ E t_cut < E t) ∧
      (∀ t : Fin m, t.val < m - k → rahtAC (left t) (right t) i = 0) ∧
      (∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
        raht1BitLeakage left right k err i d = 0)) ∧
    (∀ t_cut : Fin m, t_cut.val + 1 = m - k →
      (∀ t : Fin m, m - k ≤ t.val → E t_cut < E t) →
      (E t_cut < E firstMerge ↔
        ∀ t : Fin m, t.val < m - k → rahtAC (left t) (right t) i = 0)) ∧
    (0 < D → ∀ t_cut : Fin m, t_cut.val + 1 = m - k →
      (∀ t : Fin m, m - k ≤ t.val → E t_cut < E t) →
      (E t_cut < E firstMerge ↔
        ∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
          raht1BitLeakage left right k err i d = 0)) := by sorry

theorem thm_5a_clusterMean_union_and_greedy_ward_raht {n m D : ℕ}
    (T : ValidRAHTMergeTree n m) (X : Fin n → Fin D → ℝ)
    (hgreedy : IsGreedyWardTree T X) :
    (∀ (A B : Finset (Fin n)), A.Nonempty → B.Nonempty → Disjoint A B →
      clusterMean X (A ∪ B) =
        mergedMean (A.card : ℝ) (clusterMean X A) (B.card : ℝ) (clusterMean X B)) ∧
    (∀ t₁ t₂ : Fin m, t₁ ≤ t₂ → rahtMergeEnergy T X t₁ ≤ rahtMergeEnergy T X t₂) ∧
    (0 < m → 0 < D → ∀ (i : Fin n) (k : ℕ),
      ∃ firstMerge : Fin m,
        i ∈ T.left firstMerge ∪ T.right firstMerge ∧
        (∀ t : Fin m, i ∈ T.left t ∪ T.right t → firstMerge ≤ t) ∧
        ((∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
            raht1BitLeakage T.left T.right k err i d = 0) ↔
          m - k ≤ firstMerge.val) ∧
        (∀ t_cut : Fin m, t_cut.val + 1 = m - k →
          (∀ t : Fin m, m - k ≤ t.val → rahtMergeEnergy T X t_cut < rahtMergeEnergy T X t) →
          (rahtMergeEnergy T X t_cut < rahtMergeEnergy T X firstMerge ↔
            ∀ (err : Fin m → Fin D → ℝ) (d : Fin D),
              raht1BitLeakage T.left T.right k err i d = 0))) := by sorry

theorem thm_5a_kyfan_max_principle {k m n : ℕ}
    (Q : Fin k → Fin n → ℝ) (v : Fin m → Fin n → ℝ) (lam : Fin m → ℝ)
    (hQ : isOrthonormalRows Q)
    (hv : isOrthonormalRows v)
    (hlam_nn : ∀ j : Fin m, 0 ≤ lam j)
    (hlam_anti : ∀ j₁ j₂ : Fin m, j₁ ≤ j₂ → lam j₂ ≤ lam j₁) :
    ∑ r : Fin k, spectralQuadForm lam v (Q r) ≤
      ∑ j : Fin m, if j.val < k then lam j else 0 := by sorry

theorem thm_5a_entropy_kl_effective_rank_wall {m : ℕ}
    (p : Fin m → ℝ) (k : ℕ)
    (hp : isProbDist p)
    (hk1 : 1 ≤ k) (hkm : k < m) :
    shannonEntropyNat p ≤
      Real.log (m : ℝ) -
        binaryKL (∑ j : Fin m, if j.val < k then p j else 0) ((k : ℝ) / (m : ℝ)) ∧
    binaryKL (∑ j : Fin m, if j.val < k then p j else 0) ((k : ℝ) / (m : ℝ)) ≤
      Real.log ((m : ℝ) / effectiveRank p) := by sorry

theorem thm_5a_orthogonal_kyfan_kl_wall {n k : ℕ}
    (Q : Fin (n - 1) → Fin n → ℝ)
    (v : Fin (n - 1) → Fin n → ℝ)
    (lam : Fin (n - 1) → ℝ)
    (hk1 : 1 ≤ k) (hkn : k < n - 1)
    (hQ : isOrthonormalRows Q)
    (hv : isOrthonormalRows v)
    (hlam_nn : ∀ j : Fin (n - 1), 0 ≤ lam j)
    (hlam_anti : ∀ j₁ j₂ : Fin (n - 1), j₁ ≤ j₂ → lam j₂ ≤ lam j₁)
    (hT_pos : 0 < ∑ j : Fin (n - 1), lam j)
    (hE_anti : ∀ r₁ r₂ : Fin (n - 1), r₁ ≤ r₂ →
      spectralQuadForm lam v (Q r₂) ≤ spectralQuadForm lam v (Q r₁))
    (hE_total : (∑ r : Fin (n - 1), spectralQuadForm lam v (Q r)) =
      ∑ j : Fin (n - 1), lam j) :
    ((k : ℝ) / ((n - 1 : ℕ) : ℝ)) ≤
      topKEnergyFrac (fun r => spectralQuadForm lam v (Q r)) k ∧
    topKEnergyFrac (fun r => spectralQuadForm lam v (Q r)) k ≤
      topKEnergyFrac lam k ∧
    topKEnergyFrac lam k ≤ 1 ∧
    binaryKL (topKEnergyFrac (fun r => spectralQuadForm lam v (Q r)) k)
        ((k : ℝ) / ((n - 1 : ℕ) : ℝ)) ≤
      binaryKL (topKEnergyFrac lam k) ((k : ℝ) / ((n - 1 : ℕ) : ℝ)) ∧
    binaryKL (topKEnergyFrac lam k) ((k : ℝ) / ((n - 1 : ℕ) : ℝ)) ≤
      Real.log (((n - 1 : ℕ) : ℝ) / effectiveRank (normalizeDist lam)) ∧
    (∀ f_crit : ℝ, ((k : ℝ) / ((n - 1 : ℕ) : ℝ)) ≤ f_crit → f_crit ≤ 1 →
      Real.exp (-binaryKL f_crit ((k : ℝ) / ((n - 1 : ℕ) : ℝ))) <
        effectiveRank (normalizeDist lam) / ((n - 1 : ℕ) : ℝ) →
      topKEnergyFrac (fun r => spectralQuadForm lam v (Q r)) k < f_crit) := by sorry

theorem thm_5a_two_tier_distortion_fcrit
    (c_hi c_bar c_lo f_k : ℝ)
    (hc1 : c_hi < c_bar) (hc2 : c_bar < c_lo) :
    (c_hi * f_k + c_lo * (1 - f_k) < c_bar ↔
      (c_lo - c_bar) / (c_lo - c_hi) < f_k) ∧
    (((4 : ℝ) ^ (-1 : ℤ) - (4 : ℝ) ^ (-2 : ℤ)) /
      ((4 : ℝ) ^ (-1 : ℤ) - (4 : ℝ) ^ (-4 : ℤ)) = (48 / 63 : ℝ)) := by sorry
