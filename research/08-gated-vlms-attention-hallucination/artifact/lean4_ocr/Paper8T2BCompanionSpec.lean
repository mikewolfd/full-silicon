/-
  Paper8T2BCompanionSpec.lean
  ===========================
  Frozen challenge signatures for the 11 companion T2B-track theorems
  (Emitted-Token Blindness, Disjoint 2-Subset Softmax TV Perturbation,
  Async ANE Overlap Latency Roofline, Raw Multiset / Catalan-Dyck Spatial Conservation,
  and SCoRE-SDR Batch Risk Control via e-BH).

  NOTE: These 11 theorems belong to the companion T2B track and lie OUTSIDE
  Paper #8's published `main.tex` (whose 12 formal claims live in `Paper8OCRSpec.lean`
  and `Paper8OCRProofs.lean`). They are preserved here cleanly with zero deleted proofs.

  Matches `Paper8T2BCompanionProofs.lean` declaration-for-declaration up to `:=`.
-/

import Paper8OCRDefs

open scoped BigOperators

/-! ### Companion Group 1: Emitted-Token Blindness (T2B Thms 1–5) -/

theorem le_cam_silent_recall_floor {N : ℕ} (P₀ Q φ : Fin N → ℝ) (η : ℝ)
    (hP₀ : p8IsProbDist P₀) (hQ : p8IsProbDist Q)
    (hφ0 : ∀ i : Fin N, 0 ≤ φ i) (hφ1 : ∀ i : Fin N, φ i ≤ 1)
    (htv : p8TVDist Q P₀ ≤ η) :
    (∑ i : Fin N, Q i * φ i) ≤ min 1 ((∑ i : Fin N, P₀ i * φ i) + η) := by sorry

theorem emitted_token_blindness_auroc_ceiling {N : ℕ} (s P₀ Q : Fin N → ℝ) (η : ℝ)
    (hP₀ : p8IsProbDist P₀) (hQ : p8IsProbDist Q)
    (hη1 : η ≤ 1) (htv : p8TVDist Q P₀ ≤ η) :
    aurocScore s P₀ Q ≤ (1 / 2 : ℝ) + η - η ^ 2 / 2 := by sorry

theorem emitted_token_blindness_3point_attainment (η : ℝ) (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    p8IsProbDist (![0, 1 - η, η] : Fin 3 → ℝ) ∧
    p8IsProbDist (![η, 1 - η, 0] : Fin 3 → ℝ) ∧
    p8TVDist (![η, 1 - η, 0] : Fin 3 → ℝ) ![0, 1 - η, η] = η ∧
    aurocScore (![2, 1, 0] : Fin 3 → ℝ) ![0, 1 - η, η] ![η, 1 - η, 0] =
      (1 / 2 : ℝ) + η - η ^ 2 / 2 := by sorry

theorem emitted_token_blindness_mixture_ceiling {N : ℕ}
    (s P₀ P₁_vis P₁_sil : Fin N → ℝ) (π_sil η : ℝ)
    (hP₀ : p8IsProbDist P₀) (hPv : p8IsProbDist P₁_vis) (hPs : p8IsProbDist P₁_sil)
    (hπ0 : 0 ≤ π_sil) (hπ1 : π_sil ≤ 1) (hη1 : η ≤ 1)
    (htv : p8TVDist P₁_sil P₀ ≤ η) :
    aurocScore s P₀ (fun i => (1 - π_sil) * P₁_vis i + π_sil * P₁_sil i) =
      (1 - π_sil) * aurocScore s P₀ P₁_vis + π_sil * aurocScore s P₀ P₁_sil ∧
    aurocScore s P₀ (fun i => (1 - π_sil) * P₁_vis i + π_sil * P₁_sil i) ≤
      1 - (π_sil / 2) * (1 - η) ^ 2 := by sorry

theorem emitted_token_blindness_fpr_and_escalation_floor
    (π_sil p_err R TPR_vis TPR_sil β η : ℝ)
    (hπ : 0 < π_sil) (hπ1 : π_sil ≤ 1) (hp0 : 0 ≤ p_err) (hp1 : p_err ≤ 1)
    (hR : R = (1 - π_sil) * TPR_vis + π_sil * TPR_sil)
    (hvis : TPR_vis ≤ 1) (hsil : TPR_sil ≤ β + η) :
    1 - (1 - R) / π_sil - η ≤ β ∧
    p_err * R + (1 - p_err) * (1 - (1 - R) / π_sil - η) ≤
      p_err * R + (1 - p_err) * β := by sorry

/-! ### Companion Group 2: Disjoint 2-Subset Softmax TV Perturbation (T2B Thm 8) -/

theorem single_head_softmax_tv_perturbation {V : ℕ} [NeZero V]
    (P_miss P_kept : Finset (Fin V)) (hdisj : Disjoint P_miss P_kept)
    (z₀ z₁ : Fin V → ℝ) (εA Δ_miss δ_kept : ℝ)
    (hε1 : εA ≤ 1) (hΔ : 0 ≤ Δ_miss) (hδ : 0 ≤ δ_kept)
    (hmass : ∑ j ∈ P_miss, p8Softmax z₀ j ≤ εA)
    (hfixed : ∀ j : Fin V, j ∉ P_miss → j ∉ P_kept → z₁ j = z₀ j)
    (hmiss : ∀ j : Fin V, j ∈ P_miss → |z₁ j - z₀ j| ≤ Δ_miss)
    (hkept : ∀ j : Fin V, j ∈ P_kept → |z₁ j - z₀ j| ≤ δ_kept) :
    p8TVDist (p8Softmax z₁) (p8Softmax z₀) ≤
      phiEnvelope εA Δ_miss + Real.tanh (δ_kept / 2) := by sorry

/-! ### Companion Group 3: Async ANE Overlap Roofline & Spatial Conservation (T2B Thms 12–14) -/

theorem async_ane_overlap_roofline (T_ipc T_gpu T_ane T_cpu η_bw γ_ane M : ℝ) :
    asyncANELatency T_ipc T_gpu T_ane T_cpu 0 M =
      T_ipc + max T_gpu (M * T_ane) + T_cpu ∧
    (γ_ane * T_ane ≤ (1 + η_bw) * T_gpu →
      asyncANELatency T_ipc T_gpu T_ane T_cpu η_bw γ_ane =
        T_ipc + (1 + η_bw) * T_gpu + T_cpu) ∧
    (T_ipc + T_cpu + η_bw * T_gpu < T_ane ∧
      T_ipc + T_cpu + γ_ane * T_ane < T_gpu + T_ane →
      asyncANELatency T_ipc T_gpu T_ane T_cpu η_bw γ_ane < T_gpu + T_ane) := by sorry

theorem raw_multiset_deficit_antitone {W : ℕ} (nA nO₁ nO₂ : Fin W → ℝ)
    (hle : ∀ w : Fin W, nO₁ w ≤ nO₂ w) :
    rawMultisetDeficit nA nO₂ ≤ rawMultisetDeficit nA nO₁ := by sorry

theorem catalan_dyck_subcritical_bound (L p₀ : ℝ) (k Δ : ℕ)
    (hL : 0 ≤ L) (hp₀ : 0 ≤ p₀) (hk : 2 ≤ k) (hΔ : 2 ≤ Δ) :
    (L / (k : ℝ)) * ((Nat.centralBinom (k - 1) : ℝ) / (k : ℝ)) *
      (Δ : ℝ) * (((Δ : ℝ) - 1) ^ (k - 2)) * p₀ ^ k ≤
      (L * (Δ : ℝ) / (4 * (k : ℝ) ^ 2 * ((Δ : ℝ) - 1) ^ 2)) *
        (4 * ((Δ : ℝ) - 1) * p₀) ^ k := by sorry

/-! ### Companion Group 4: SCoRE-SDR Batch Risk Control via e-BH (Bai & Jin 2026) -/

theorem ebh_finite_sum_sdr_bound {Ω m : ℕ} (hm : 0 < m)
    (P : Fin Ω → ℝ) (L e : Fin Ω → Fin m → ℝ)
    (S : Fin Ω → Finset (Fin m)) (α : ℝ)
    (hP : p8IsProbDist P) (hα : 0 < α)
    (hL : ∀ ω j, 0 ≤ L ω j) (he : ∀ ω j, 0 ≤ e ω j)
    (h_ebh : ∀ ω, ∀ j ∈ S ω, (m : ℝ) / (α * ((S ω).card : ℝ)) ≤ e ω j)
    (h_valid : (∑ j : Fin m, ∑ ω : Fin Ω, P ω * L ω j * e ω j) ≤ (m : ℝ)) :
    (∑ ω : Fin Ω, P ω * (if (S ω).Nonempty then
        (∑ j ∈ S ω, L ω j) / ((S ω).card : ℝ) else 0)) ≤ α := by sorry

theorem score_sdr_loo_conformal_evalue_valid {n : ℕ}
    (l : Fin (n + 1) → ℝ) (accept : Fin (n + 1) → Prop) [DecidablePred accept]
    (B : ℝ) (hB : 0 < B) (hl0 : ∀ i, 0 ≤ l i) (hlB : ∀ i, l i ≤ B) :
    let e : Fin (n + 1) → ℝ := fun i =>
      (((n + 1 : ℕ) : ℝ) * (if accept i then 1 else 0)) /
        (B + ∑ k ∈ Finset.univ.erase i, if accept k then l k else 0)
    (∀ i : Fin (n + 1), 0 ≤ e i) ∧
    (1 / ((n + 1 : ℕ) : ℝ)) * (∑ i : Fin (n + 1), l i * e i) ≤ 1 := by sorry
