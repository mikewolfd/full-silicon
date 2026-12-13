/-
  Paper8T2BCompanionProofs.lean
  =============================
  Pure-kernel Lean 4.36 machine-checked proofs for all 9 frozen companion T2B-track
  theorems in `Paper8T2BCompanionSpec.lean`.

  NOTE: These 9 theorems belong to the companion T2B track and lie OUTSIDE
  Paper #8's published `main.tex` (whose 12 theorems live in `Paper8OCRSpec.lean`
  and `Paper8OCRProofs.lean`).

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Paper8OCRDefs
import Paper8OCRProofs

open scoped BigOperators

private lemma t2b_sum_div {ι : Type*} (s : Finset ι) (f : ι → ℝ) (a : ℝ) :
    (∑ i ∈ s, f i) / a = ∑ i ∈ s, f i / a := by
  simp_rw [div_eq_mul_inv, Finset.sum_mul]

private lemma t2b_tv_decomp {N : ℕ} (P₀ Q : Fin N → ℝ)
    (hP₀ : p8IsProbDist P₀) (hQ : p8IsProbDist Q) :
    let m : Fin N → ℝ := fun i => min (P₀ i) (Q i)
    let a : Fin N → ℝ := fun i => max (Q i - P₀ i) 0
    let b : Fin N → ℝ := fun i => max (P₀ i - Q i) 0
    (∀ i, Q i = m i + a i) ∧
    (∀ i, P₀ i = m i + b i) ∧
    (∀ i, 0 ≤ m i ∧ 0 ≤ a i ∧ 0 ≤ b i) ∧
    (∑ i, a i = p8TVDist Q P₀) ∧
    (∑ i, b i = p8TVDist Q P₀) ∧
    (∑ i, m i = 1 - p8TVDist Q P₀) ∧
    (0 ≤ p8TVDist Q P₀ ∧ p8TVDist Q P₀ ≤ 1) := by
  dsimp only
  set m : Fin N → ℝ := fun i => min (P₀ i) (Q i)
  set a : Fin N → ℝ := fun i => max (Q i - P₀ i) 0
  set b : Fin N → ℝ := fun i => max (P₀ i - Q i) 0
  have hQm : ∀ i, Q i = m i + a i := fun i => by
    dsimp only [m, a]
    rcases le_total (P₀ i) (Q i) with h | h
    · rw [min_eq_left h, max_eq_left (sub_nonneg.mpr h)]; ring
    · rw [min_eq_right h, max_eq_right (sub_nonpos.mpr h)]; ring
  have hPm : ∀ i, P₀ i = m i + b i := fun i => by
    dsimp only [m, b]
    rcases le_total (P₀ i) (Q i) with h | h
    · rw [min_eq_left h, max_eq_right (sub_nonpos.mpr h)]; ring
    · rw [min_eq_right h, max_eq_left (sub_nonneg.mpr h)]; ring
  have hnn : ∀ i, 0 ≤ m i ∧ 0 ≤ a i ∧ 0 ≤ b i := fun i =>
    ⟨le_min (hP₀.1 i) (hQ.1 i), le_max_right _ _, le_max_right _ _⟩
  have habs : ∀ i, |Q i - P₀ i| = a i + b i := fun i => by
    dsimp only [a, b]
    rcases le_total (P₀ i) (Q i) with h | h
    · rw [abs_of_nonneg (sub_nonneg.mpr h), max_eq_left (sub_nonneg.mpr h),
          max_eq_right (sub_nonpos.mpr h)]; ring
    · rw [abs_of_nonpos (sub_nonpos.mpr h), max_eq_right (sub_nonpos.mpr h),
          max_eq_left (sub_nonneg.mpr h)]; ring
  have hsub : ∀ i, Q i - P₀ i = a i - b i := fun i => by
    rw [hQm i, hPm i]; ring
  have hbal : (∑ i : Fin N, a i) = ∑ i : Fin N, b i := by
    have h0 : ∑ i : Fin N, (Q i - P₀ i) = 0 := by
      rw [Finset.sum_sub_distrib, hQ.2, hP₀.2, sub_self]
    simp_rw [hsub, Finset.sum_sub_distrib] at h0
    linarith
  have h2tv : (∑ i : Fin N, a i) + (∑ i : Fin N, b i) = 2 * p8TVDist Q P₀ := by
    unfold p8TVDist
    rw [← Finset.sum_add_distrib]
    have : ∑ i : Fin N, |Q i - P₀ i| = ∑ i : Fin N, (a i + b i) :=
      Finset.sum_congr rfl fun i _ => habs i
    linarith
  have hsum_a : ∑ i : Fin N, a i = p8TVDist Q P₀ := by linarith
  have hsum_b : ∑ i : Fin N, b i = p8TVDist Q P₀ := by linarith
  have hsum_m : ∑ i : Fin N, m i = 1 - p8TVDist Q P₀ := by
    have hQsum : ∑ i : Fin N, Q i = (∑ i : Fin N, m i) + ∑ i : Fin N, a i := by
      rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => hQm i
    linarith [hQ.2]
  have htv_nn : 0 ≤ p8TVDist Q P₀ := by
    rw [← hsum_a]; exact Finset.sum_nonneg fun i _ => (hnn i).2.1
  have htv_le1 : p8TVDist Q P₀ ≤ 1 := by
    have hm_nn : 0 ≤ ∑ i : Fin N, m i := Finset.sum_nonneg fun i _ => (hnn i).1
    linarith
  exact ⟨hQm, hPm, hnn, hsum_a, hsum_b, hsum_m, htv_nn, htv_le1⟩

/-! ### Companion Group 1: Emitted-Token Blindness (T2B Thms 1–5) -/

theorem le_cam_silent_recall_floor {N : ℕ} (P₀ Q φ : Fin N → ℝ) (η : ℝ)
    (hP₀ : p8IsProbDist P₀) (hQ : p8IsProbDist Q)
    (hφ0 : ∀ i : Fin N, 0 ≤ φ i) (hφ1 : ∀ i : Fin N, φ i ≤ 1)
    (htv : p8TVDist Q P₀ ≤ η) :
    (∑ i : Fin N, Q i * φ i) ≤ min 1 ((∑ i : Fin N, P₀ i * φ i) + η) := by
  have hd := t2b_tv_decomp P₀ Q hP₀ hQ
  rcases hd with ⟨hQm, hPm, hnn, hsum_a, _, _, _, _⟩
  refine le_min ?_ ?_
  · calc ∑ i : Fin N, Q i * φ i ≤ ∑ i : Fin N, Q i * 1 :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hφ1 i) (hQ.1 i)
      _ = 1 := by simp [hQ.2]
  · have hdiff : (∑ i : Fin N, Q i * φ i) - (∑ i : Fin N, P₀ i * φ i) ≤ p8TVDist Q P₀ := by
      rw [← Finset.sum_sub_distrib, ← hsum_a]
      refine Finset.sum_le_sum fun i _ => ?_
      have h1 : Q i * φ i - P₀ i * φ i = (Q i - P₀ i) * φ i := by ring
      rw [h1]
      have h2 : Q i - P₀ i ≤ max (Q i - P₀ i) 0 := le_max_left _ _
      calc (Q i - P₀ i) * φ i ≤ max (Q i - P₀ i) 0 * φ i :=
            mul_le_mul_of_nonneg_right h2 (hφ0 i)
        _ ≤ max (Q i - P₀ i) 0 * 1 :=
            mul_le_mul_of_nonneg_left (hφ1 i) (le_max_right _ _)
        _ = max (Q i - P₀ i) 0 := mul_one _
    linarith

theorem emitted_token_blindness_auroc_ceiling {N : ℕ} (s P₀ Q : Fin N → ℝ) (η : ℝ)
    (hP₀ : p8IsProbDist P₀) (hQ : p8IsProbDist Q)
    (hη1 : η ≤ 1) (htv : p8TVDist Q P₀ ≤ η) :
    aurocScore s P₀ Q ≤ (1 / 2 : ℝ) + η - η ^ 2 / 2 := by
  have hd := t2b_tv_decomp P₀ Q hP₀ hQ
  rcases hd with ⟨hQm, hPm, hnn, hsum_a, hsum_b, hsum_m, htv_nn, htv_le1⟩
  set m : Fin N → ℝ := fun i => min (P₀ i) (Q i)
  set a : Fin N → ℝ := fun i => max (Q i - P₀ i) 0
  set b : Fin N → ℝ := fun i => max (P₀ i - Q i) 0
  set δ := p8TVDist Q P₀
  have hK_sym : ∀ x y : ℝ, aurocKernel x y + aurocKernel y x = 1 := by
    intro x y; unfold aurocKernel
    rcases lt_trichotomy x y with h | rfl | h
    · simp only [h, not_lt.mpr h.le, h.ne', ↓reduceIte]; norm_num
    · simp only [lt_irrefl x, ↓reduceIte]; norm_num
    · simp only [h, not_lt.mpr h.le, h.ne', ↓reduceIte]; norm_num
  have hK_le1 : ∀ x y : ℝ, aurocKernel x y ≤ 1 := by
    intro x y; unfold aurocKernel
    split_ifs <;> norm_num
  have h_mm : ∑ i : Fin N, ∑ j : Fin N, m i * m j * aurocKernel (s i) (s j) =
      (1 / 2 : ℝ) * (1 - δ) ^ 2 := by
    have htwice : 2 * (∑ i : Fin N, ∑ j : Fin N, m i * m j * aurocKernel (s i) (s j)) =
        (∑ i : Fin N, m i) ^ 2 := by
      have hswap : ∑ i : Fin N, ∑ j : Fin N, m i * m j * aurocKernel (s i) (s j) =
          ∑ i : Fin N, ∑ j : Fin N, m i * m j * aurocKernel (s j) (s i) := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
      calc 2 * (∑ i : Fin N, ∑ j : Fin N, m i * m j * aurocKernel (s i) (s j))
          = (∑ i : Fin N, ∑ j : Fin N, m i * m j * aurocKernel (s i) (s j)) +
            (∑ i : Fin N, ∑ j : Fin N, m i * m j * aurocKernel (s j) (s i)) := by linarith
        _ = ∑ i : Fin N, ∑ j : Fin N, m i * m j * (aurocKernel (s i) (s j) + aurocKernel (s j) (s i)) := by
            rw [← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun j _ => by ring
        _ = ∑ i : Fin N, ∑ j : Fin N, m i * m j := by
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            rw [hK_sym, mul_one]
        _ = (∑ i : Fin N, m i) ^ 2 := by
            rw [sq, Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
    rw [hsum_m] at htwice
    linarith
  have h_bound : ∀ u v : Fin N → ℝ, (∀ i, 0 ≤ u i) → (∀ j, 0 ≤ v j) →
      ∑ i : Fin N, ∑ j : Fin N, u i * v j * aurocKernel (s i) (s j) ≤
        (∑ i : Fin N, u i) * (∑ j : Fin N, v j) := by
    intro u v hu hv
    calc ∑ i : Fin N, ∑ j : Fin N, u i * v j * aurocKernel (s i) (s j)
        ≤ ∑ i : Fin N, ∑ j : Fin N, u i * v j * 1 :=
          Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ =>
            mul_le_mul_of_nonneg_left (hK_le1 _ _) (mul_nonneg (hu i) (hv j))
      _ = (∑ i : Fin N, u i) * (∑ j : Fin N, v j) := by
          simp_rw [mul_one]; rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
  have h_ma := h_bound m a (fun i => (hnn i).1) (fun j => (hnn j).2.1)
  have h_bm := h_bound b m (fun i => (hnn i).2.2) (fun j => (hnn j).1)
  have h_ba := h_bound b a (fun i => (hnn i).2.2) (fun j => (hnn j).2.1)
  rw [hsum_m, hsum_a] at h_ma
  rw [hsum_b, hsum_m] at h_bm
  rw [hsum_b, hsum_a] at h_ba
  have hexpand : aurocScore s P₀ Q =
      (∑ i : Fin N, ∑ j : Fin N, m i * m j * aurocKernel (s i) (s j)) +
      (∑ i : Fin N, ∑ j : Fin N, m i * a j * aurocKernel (s i) (s j)) +
      (∑ i : Fin N, ∑ j : Fin N, b i * m j * aurocKernel (s i) (s j)) +
      (∑ i : Fin N, ∑ j : Fin N, b i * a j * aurocKernel (s i) (s j)) := by
    unfold aurocScore
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hPm i, hQm j]; ring
  have hδ_bound : aurocScore s P₀ Q ≤ (1 / 2 : ℝ) + δ - δ ^ 2 / 2 := by
    rw [hexpand, h_mm]; linarith
  have hmono : (1 / 2 : ℝ) + δ - δ ^ 2 / 2 ≤ (1 / 2 : ℝ) + η - η ^ 2 / 2 := by
    have hdiff : ((1 / 2 : ℝ) + η - η ^ 2 / 2) - ((1 / 2 : ℝ) + δ - δ ^ 2 / 2) =
        (η - δ) * (1 - (η + δ) / 2) := by ring
    have hnn' : 0 ≤ (η - δ) * (1 - (η + δ) / 2) := mul_nonneg (by linarith) (by linarith)
    linarith
  exact hδ_bound.trans hmono

theorem emitted_token_blindness_3point_attainment (η : ℝ) (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    p8IsProbDist (![0, 1 - η, η] : Fin 3 → ℝ) ∧
    p8IsProbDist (![η, 1 - η, 0] : Fin 3 → ℝ) ∧
    p8TVDist (![η, 1 - η, 0] : Fin 3 → ℝ) ![0, 1 - η, η] = η ∧
    aurocScore (![2, 1, 0] : Fin 3 → ℝ) ![0, 1 - η, η] ![η, 1 - η, 0] =
      (1 / 2 : ℝ) + η - η ^ 2 / 2 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · refine ⟨fun i => ?_, ?_⟩
    · fin_cases i <;> simp <;> linarith
    · simp [Fin.sum_univ_three]
  · refine ⟨fun i => ?_, ?_⟩
    · fin_cases i <;> simp <;> linarith
    · simp [Fin.sum_univ_three]
  · unfold p8TVDist
    rw [Fin.sum_univ_three]
    simp [abs_of_nonneg hη0, abs_neg]
    ring
  · unfold aurocScore
    simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_two, aurocKernel]
    norm_num
    ring

theorem emitted_token_blindness_mixture_ceiling {N : ℕ}
    (s P₀ P₁_vis P₁_sil : Fin N → ℝ) (π_sil η : ℝ)
    (hP₀ : p8IsProbDist P₀) (hPv : p8IsProbDist P₁_vis) (hPs : p8IsProbDist P₁_sil)
    (hπ0 : 0 ≤ π_sil) (hπ1 : π_sil ≤ 1) (hη1 : η ≤ 1)
    (htv : p8TVDist P₁_sil P₀ ≤ η) :
    aurocScore s P₀ (fun i => (1 - π_sil) * P₁_vis i + π_sil * P₁_sil i) =
      (1 - π_sil) * aurocScore s P₀ P₁_vis + π_sil * aurocScore s P₀ P₁_sil ∧
    aurocScore s P₀ (fun i => (1 - π_sil) * P₁_vis i + π_sil * P₁_sil i) ≤
      1 - (π_sil / 2) * (1 - η) ^ 2 := by
  have hlin : aurocScore s P₀ (fun i => (1 - π_sil) * P₁_vis i + π_sil * P₁_sil i) =
      (1 - π_sil) * aurocScore s P₀ P₁_vis + π_sil * aurocScore s P₀ P₁_sil := by
    unfold aurocScore
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hvis_le1 : aurocScore s P₀ P₁_vis ≤ 1 := by
    unfold aurocScore
    have hK_le1 : ∀ x y : ℝ, aurocKernel x y ≤ 1 := fun x y => by
      unfold aurocKernel; split_ifs <;> norm_num
    calc ∑ i : Fin N, ∑ j : Fin N, P₀ i * P₁_vis j * aurocKernel (s i) (s j)
        ≤ ∑ i : Fin N, ∑ j : Fin N, P₀ i * P₁_vis j * 1 :=
          Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ =>
            mul_le_mul_of_nonneg_left (hK_le1 _ _) (mul_nonneg (hP₀.1 i) (hPv.1 j))
      _ = (∑ i : Fin N, P₀ i) * (∑ j : Fin N, P₁_vis j) := by
          simp_rw [mul_one]; rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
      _ = 1 := by rw [hP₀.2, hPv.2, mul_one]
  have hsil_le := emitted_token_blindness_auroc_ceiling s P₀ P₁_sil η hP₀ hPs hη1 htv
  refine ⟨hlin, ?_⟩
  rw [hlin]
  nlinarith

theorem emitted_token_blindness_fpr_and_escalation_floor
    (π_sil p_err R TPR_vis TPR_sil β η : ℝ)
    (hπ : 0 < π_sil) (hπ1 : π_sil ≤ 1) (hp0 : 0 ≤ p_err) (hp1 : p_err ≤ 1)
    (hR : R = (1 - π_sil) * TPR_vis + π_sil * TPR_sil)
    (hvis : TPR_vis ≤ 1) (hsil : TPR_sil ≤ β + η) :
    1 - (1 - R) / π_sil - η ≤ β ∧
    p_err * R + (1 - p_err) * (1 - (1 - R) / π_sil - η) ≤
      p_err * R + (1 - p_err) * β := by
  have _ : 0 ≤ p_err := hp0
  have h1 : 1 - R ≥ π_sil * (1 - β - η) := by
    have hbound : R ≤ (1 - π_sil) * 1 + π_sil * (β + η) := by nlinarith
    nlinarith
  have hdiv : 1 - β - η ≤ (1 - R) / π_sil := (le_div_iff₀ hπ).mpr (by linarith)
  have hβ : 1 - (1 - R) / π_sil - η ≤ β := by linarith
  exact ⟨hβ, by nlinarith⟩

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
      phiEnvelope εA Δ_miss + Real.tanh (δ_kept / 2) := by
  classical
  set zhat : Fin V → ℝ := fun j => if j ∈ P_miss then z₁ j else z₀ j
  have htri : p8TVDist (p8Softmax z₁) (p8Softmax z₀) ≤
      p8TVDist (p8Softmax z₁) (p8Softmax zhat) + p8TVDist (p8Softmax zhat) (p8Softmax z₀) := by
    unfold p8TVDist
    rw [← mul_add, ← Finset.sum_add_distrib]
    refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ => ?_) (by norm_num)
    exact abs_sub_le (p8Softmax z₁ j) (p8Softmax zhat j) (p8Softmax z₀ j)
  have hleg1 : p8TVDist (p8Softmax zhat) (p8Softmax z₀) ≤ phiEnvelope εA Δ_miss := by
    have heq : zhat = fun j => z₀ j + (zhat j - z₀ j) := by ext j; ring
    rw [heq]
    have h1 := softmax_subset_tv_le_phi_envelope P_miss z₀ (fun j => zhat j - z₀ j) Δ_miss hΔ
      (fun j hj => by dsimp only [zhat]; simp only [hj, ↓reduceIte, sub_self])
      (fun j hj => by dsimp only [zhat]; simp only [hj, ↓reduceIte]; exact hmiss j hj)
    have hZp_pos : 0 < ∑ i : Fin V, Real.exp (z₀ i) :=
      Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
    have hmass_nn : 0 ≤ ∑ j ∈ P_miss, p8Softmax z₀ j :=
      Finset.sum_nonneg fun j _ => div_nonneg (Real.exp_pos _).le hZp_pos.le
    have hmono := (phi_envelope_boundary_and_monotone (∑ j ∈ P_miss, p8Softmax z₀ j) εA Δ_miss
      hmass_nn hmass hε1 hΔ).2.2.2
    exact h1.trans hmono
  have hleg2 : p8TVDist (p8Softmax z₁) (p8Softmax zhat) ≤ Real.tanh (δ_kept / 2) := by
    have heq : z₁ = fun j => zhat j + (z₁ j - zhat j) := by ext j; ring
    rw [heq]
    have h2 := softmax_subset_tv_le_phi_envelope P_kept zhat (fun j => z₁ j - zhat j) δ_kept hδ
      (fun j hj => by
        dsimp only [zhat]
        by_cases hjm : j ∈ P_miss
        · simp only [hjm, ↓reduceIte, sub_self]
        · simp only [hjm, ↓reduceIte, hfixed j hjm hj, sub_self])
      (fun j hj => by
        have hjm : j ∉ P_miss := Finset.disjoint_right.mp hdisj hj
        dsimp only [zhat]; simp only [hjm, ↓reduceIte]; exact hkept j hj)
    have hZh_pos : 0 < ∑ i : Fin V, Real.exp (zhat i) :=
      Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
    have hkn : 0 ≤ ∑ j ∈ P_kept, p8Softmax zhat j :=
      Finset.sum_nonneg fun j _ => div_nonneg (Real.exp_pos _).le hZh_pos.le
    have hk1 : ∑ j ∈ P_kept, p8Softmax zhat j ≤ 1 := by
      have htot : ∑ j : Fin V, p8Softmax zhat j = 1 := by
        unfold p8Softmax; rw [← t2b_sum_div, div_self hZh_pos.ne']
      rw [← htot]
      exact Finset.sum_le_univ_sum_of_nonneg fun j => div_nonneg (Real.exp_pos _).le hZh_pos.le
    have hmono := phi_envelope_boundary_and_monotone (∑ j ∈ P_kept, p8Softmax zhat j) 1 δ_kept
      hkn hk1 le_rfl hδ
    rw [hmono.2.2.1] at hmono
    exact h2.trans hmono.2.2.2
  linarith

/-! ### Companion Group 3: Async ANE Overlap Roofline & Spatial Conservation (T2B Thms 12–14) -/

theorem async_ane_overlap_roofline (T_ipc T_gpu T_ane T_cpu η_bw γ_ane M : ℝ) :
    asyncANELatency T_ipc T_gpu T_ane T_cpu 0 M =
      T_ipc + max T_gpu (M * T_ane) + T_cpu ∧
    (γ_ane * T_ane ≤ (1 + η_bw) * T_gpu →
      asyncANELatency T_ipc T_gpu T_ane T_cpu η_bw γ_ane =
        T_ipc + (1 + η_bw) * T_gpu + T_cpu) ∧
    (T_ipc + T_cpu + η_bw * T_gpu < T_ane ∧
      T_ipc + T_cpu + γ_ane * T_ane < T_gpu + T_ane →
      asyncANELatency T_ipc T_gpu T_ane T_cpu η_bw γ_ane < T_gpu + T_ane) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold asyncANELatency; ring_nf
  · intro hhide
    unfold asyncANELatency
    rw [max_eq_left hhide]
  · rintro ⟨h1, h2⟩
    unfold asyncANELatency
    rcases le_total ((1 + η_bw) * T_gpu) (γ_ane * T_ane) with h | h
    · rw [max_eq_right h]; linarith
    · rw [max_eq_left h]; linarith

theorem raw_multiset_deficit_antitone {W : ℕ} (nA nO₁ nO₂ : Fin W → ℝ)
    (hle : ∀ w : Fin W, nO₁ w ≤ nO₂ w) :
    rawMultisetDeficit nA nO₂ ≤ rawMultisetDeficit nA nO₁ := by
  unfold rawMultisetDeficit
  refine Finset.sum_le_sum fun w _ => ?_
  exact max_le_max_left 0 (sub_le_sub_left (hle w) (nA w))

theorem catalan_dyck_subcritical_bound (L p₀ : ℝ) (k Δ : ℕ)
    (hL : 0 ≤ L) (hp₀ : 0 ≤ p₀) (hk : 2 ≤ k) (hΔ : 2 ≤ Δ) :
    (L / (k : ℝ)) * ((Nat.centralBinom (k - 1) : ℝ) / (k : ℝ)) *
      (Δ : ℝ) * (((Δ : ℝ) - 1) ^ (k - 2)) * p₀ ^ k ≤
      (L * (Δ : ℝ) / (4 * (k : ℝ) ^ 2 * ((Δ : ℝ) - 1) ^ 2)) *
        (4 * ((Δ : ℝ) - 1) * p₀) ^ k := by
  have hcb_nat : Nat.centralBinom (k - 1) ≤ 4 ^ (k - 1) := Nat.centralBinom_le_four_pow (k - 1)
  have hcb : (Nat.centralBinom (k - 1) : ℝ) ≤ (4 : ℝ) ^ (k - 1) := by exact_mod_cast hcb_nat
  have hk_pos : (0 : ℝ) < (k : ℝ) := by positivity
  have hΔm1_pos : (0 : ℝ) < (Δ : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (Δ : ℝ) := by exact_mod_cast hΔ
    linarith
  have hrhs : (L * (Δ : ℝ) / (4 * (k : ℝ) ^ 2 * ((Δ : ℝ) - 1) ^ 2)) *
        (4 * ((Δ : ℝ) - 1) * p₀) ^ k =
      (L / (k : ℝ)) * ((4 : ℝ) ^ (k - 1) / (k : ℝ)) *
        (Δ : ℝ) * (((Δ : ℝ) - 1) ^ (k - 2)) * p₀ ^ k := by
    have h4k : (4 : ℝ) ^ k = 4 * (4 : ℝ) ^ (k - 1) := by
      have : k = (k - 1) + 1 := by omega
      conv_lhs => rw [this, pow_succ]
      ring
    have hΔk : ((Δ : ℝ) - 1) ^ k = ((Δ : ℝ) - 1) ^ 2 * ((Δ : ℝ) - 1) ^ (k - 2) := by
      rw [← pow_add]; congr 1; omega
    rw [mul_pow, mul_pow, h4k, hΔk]
    field_simp [hk_pos.ne', hΔm1_pos.ne']
  rw [hrhs]
  have hcoef : 0 ≤ (L / (k : ℝ)) * (Δ : ℝ) * (((Δ : ℝ) - 1) ^ (k - 2)) * p₀ ^ k := by positivity
  have hdiv : (Nat.centralBinom (k - 1) : ℝ) / (k : ℝ) ≤ (4 : ℝ) ^ (k - 1) / (k : ℝ) :=
    div_le_div_of_nonneg_right hcb hk_pos.le
  have h1 : (L / (k : ℝ)) * ((Nat.centralBinom (k - 1) : ℝ) / (k : ℝ)) *
      (Δ : ℝ) * (((Δ : ℝ) - 1) ^ (k - 2)) * p₀ ^ k =
      ((Nat.centralBinom (k - 1) : ℝ) / (k : ℝ)) *
        ((L / (k : ℝ)) * (Δ : ℝ) * (((Δ : ℝ) - 1) ^ (k - 2)) * p₀ ^ k) := by ring
  have h2 : (L / (k : ℝ)) * ((4 : ℝ) ^ (k - 1) / (k : ℝ)) *
      (Δ : ℝ) * (((Δ : ℝ) - 1) ^ (k - 2)) * p₀ ^ k =
      ((4 : ℝ) ^ (k - 1) / (k : ℝ)) *
        ((L / (k : ℝ)) * (Δ : ℝ) * (((Δ : ℝ) - 1) ^ (k - 2)) * p₀ ^ k) := by ring
  rw [h1, h2]
  exact mul_le_mul_of_nonneg_right hdiv hcoef
